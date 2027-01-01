import SurpyvalProofs.CeilingRows

/-!
# The best Weibull with an offset in windows: a ceiling on a cell

**Theorem 11d** of `docs/proofs/offsets_mixtures.rst`, and the functions `η`, `η₂` and `χ` of the page before it (`etaOf`, `restOf z = η₂(z)` and `chiOf`). No data and no law are in this file.

A `CellSum` is the function of the theorem: `f(ω, x) = N log x + φ(ω) + ∑ n_j T_j(x e^(ζ_j(ω)))`, each `T_j(z)` one of `-z`, `log(1 - e^(-z))` and `-log(1 - e^(-z))`. `ω` is a point of a
rectangle `Icc lo hi` of the plane. `F = f(·, 1)` is `CellSum.F`; `S`, the slope in `x` at `1`, is `CellSum.S` (`CellSum.slope_at_one`), and `gradF`, `gradS` are the gradients of `F` and `S`.

* (a) `cell_ceiling`, (b) `cell_ceiling_falling`, (c) `cell_ceiling_steps`. The maximum over `ω` and `K` is any number `C` that none of them is above; `cell_top_exists` says that there is a greatest of them
  where `𝒦` is an interval for each entry, and so that `C` can be it.
* (d) `CellSum.hasGrad_F`, `CellSum.hasGrad_gradF`, `CellSum.slope_at_one`, `CellSum.hasGrad_S`, and `CellSum.second_along`, the second derivative along a segment, which is what (a) asks.

`cell_can_hold` is an example.

What the theorem does not need: that the `n_j` are at least `0`.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetWindow

/-! ## The functions in it -/

/-- `η₂(z) = η (1 - z - η)`, the derivative of `η` in `log z`. -/
noncomputable def restOf (z : ℝ) : ℝ := etaOf z * (1 - z - etaOf z)

lemma restOf_neg' {z : ℝ} (hz : 0 < z) : restOf z < 0 := mul_neg_of_pos_of_neg (etaOf_pos hz) (restOf_neg hz)

/-- The derivative of `log (1 - e^(-z))` in `log z` is `η`. -/
lemma logFail_in_log (y : ℝ) : HasDerivAt (fun y => log (1 - exp (-exp y))) (etaOf (exp y)) y := by
  refine ((hasDeriv_logFail (exp_pos y)).comp y (hasDerivAt_exp y)).congr_deriv ?_
  field_simp

/-- That of `η` is `η₂`. -/
lemma etaOf_in_log (y : ℝ) : HasDerivAt (fun y => etaOf (exp y)) (restOf (exp y)) y := by
  refine ((hasDeriv_etaOf (exp_pos y)).comp y (hasDerivAt_exp y)).congr_deriv ?_
  rw [restOf]; field_simp

/-- `η` falls from `1` to `0`. -/
lemma etaOf_falls : StrictAntiOn etaOf (Ioi 0) ∧ Tendsto etaOf (𝓝[>] 0) (𝓝 1) ∧ Tendsto etaOf atTop (𝓝 0) := by
  refine ⟨?_, ?_, ?_⟩
  · refine strictAntiOn_of_deriv_neg (convex_Ioi 0) (fun x hx => (hasDeriv_etaOf hx).continuousAt.continuousWithinAt) fun x hx => ?_
    have hx : 0 < x := interior_subset hx
    rw [(hasDeriv_etaOf hx).deriv]
    exact div_neg_of_neg_of_pos (restOf_neg' hx) hx
  · have h : Tendsto (fun z : ℝ => z⁻¹ * (exp (0 + z) - exp 0)) (𝓝[>] 0) (𝓝 (exp 0)) := by
      simpa [smul_eq_mul] using (hasDerivAt_iff_tendsto_slope_zero.1 (hasDerivAt_exp 0)).mono_left (nhdsGT_le_nhdsNE 0)
    have h2 := h.inv₀ (exp_ne_zero 0)
    rw [exp_zero, inv_one] at h2
    refine h2.congr fun z => ?_
    rw [zero_add, mul_inv, inv_inv, etaOf, div_eq_mul_inv]
  · have h := tendsto_pow_mul_exp_neg_atTop_nhds_zero 1
    have h2 : Tendsto (fun z : ℝ => 2 * (z ^ 1 * exp (-z))) atTop (𝓝 0) := by simpa using h.const_mul 2
    refine squeeze_zero' ?_ ?_ h2
    · filter_upwards [eventually_gt_atTop 0] with z hz using (etaOf_pos hz).le
    · filter_upwards [eventually_ge_atTop 1] with z hz
      have hz0 : 0 < z := by linarith
      have h3 := add_one_le_exp z
      rw [etaOf, div_le_iff₀ (expm1_pos hz0), pow_one]
      have e : exp (-z) * exp z = 1 := by rw [← exp_add]; simp
      have h4 : exp (-z) ≤ 1 / 2 := by nlinarith [exp_pos (-z)]
      nlinarith

/-- `χ` rises from `0` to `1`. -/
lemma chiOf_rises : MonotoneOn chiOf (Ioi 0) ∧ Tendsto chiOf (𝓝[>] 0) (𝓝 0) ∧ Tendsto chiOf atTop (𝓝 1) := by
  have e : ∀ z ∈ Ioi (0:ℝ), chiOf z = 1 - etaOf z * (z + etaOf z) := fun z hz => by rw [etaOf_chiOf hz]; ring
  refine ⟨fun v hv w _ h => chiOf_mono hv h, ?_, ?_⟩
  · have h1 := etaOf_falls.2.1
    have h2 : Tendsto (fun z : ℝ => z) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
    have h3 := (h1.mul (h2.add h1)).const_sub 1
    rw [show (1:ℝ) - 1 * (0 + 1) = 0 by ring] at h3
    exact h3.congr' (eventually_mem_nhdsWithin.mono fun z hz => (e z hz).symm)
  · have h1 := etaOf_falls.2.2
    have h2 : Tendsto (fun z : ℝ => z * etaOf z) atTop (𝓝 0) := by
      have h := (tendsto_pow_mul_exp_neg_atTop_nhds_zero 2).const_mul 2
      rw [mul_zero] at h
      refine squeeze_zero' ?_ ?_ h
      · filter_upwards [eventually_gt_atTop 0] with z hz using mul_nonneg hz.le (etaOf_pos hz).le
      · filter_upwards [eventually_ge_atTop 1] with z hz
        have hz0 : 0 < z := by linarith
        have h3 := add_one_le_exp z
        have e : exp (-z) * exp z = 1 := by rw [← exp_add]; simp
        have h4 : exp (-z) ≤ 1 / 2 := by nlinarith [exp_pos (-z)]
        have h5 : etaOf z ≤ 2 * (z * exp (-z)) := by
          rw [etaOf, div_le_iff₀ (expm1_pos hz0)]
          nlinarith
        nlinarith [mul_le_mul_of_nonneg_left h5 hz0.le]
    have h3 := (h2.add (h1.mul h1)).const_sub 1
    rw [show (1:ℝ) - (0 + 0 * 0) = 1 by ring] at h3
    refine h3.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with z hz
    rw [e z hz]; ring

/-- `η / x` at `x z` is the slope of `log (1 - e^(-x z))` in `x`. -/
lemma logFail_in_scale {z x : ℝ} (hz : 0 < z) (hx : 0 < x) :
    HasDerivAt (fun x => log (1 - exp (-(x * z)))) (etaOf (x * z) / x) x ∧ HasDerivAt (fun x => etaOf (x * z) / x) (-((1 - chiOf (x * z)) / x ^ 2)) x := by
  have hxz := mul_pos hx hz
  have d : HasDerivAt (fun x => x * z) z x := by simpa using (hasDerivAt_id x).mul_const z
  constructor
  · refine (HasDerivAt.comp x (hasDeriv_logFail hxz) d).congr_deriv ?_
    field_simp
  · refine ((HasDerivAt.comp x (hasDeriv_etaOf hxz) d).div (hasDerivAt_id x) hx.ne').congr_deriv ?_
    rw [← etaOf_chiOf hxz]
    simp only [id, Function.comp_apply]
    field_simp
    ring

/-- **The display on `χ`**: minus the second derivative of `log (1 - e^(-x z))` in `x` is `(1 - χ(x z)) / x²`, and `χ(x z) / x² ≤ z² / 12`. -/
theorem window_chi {z x : ℝ} (hz : 0 < z) (hx : 0 < x) :
    -deriv (deriv fun x => log (1 - exp (-(x * z)))) x = (1 - chiOf (x * z)) / x ^ 2 ∧ chiOf (x * z) / x ^ 2 ≤ z ^ 2 / 12 := by
  constructor
  · have e : deriv (fun x => log (1 - exp (-(x * z)))) =ᶠ[𝓝 x] fun x => etaOf (x * z) / x := by
      filter_upwards [Ioi_mem_nhds hx] with y hy using (logFail_in_scale hz hy).1.deriv
    rw [e.deriv_eq, (logFail_in_scale hz hx).2.deriv, neg_neg]
  · rw [div_le_iff₀ (by positivity)]
    have := chiOf_le (mul_pos hx hz)
    nlinarith

/-! ## The function on a cell -/

/-- The three kinds of `T(z)`. -/
inductive ScaleKind where
  /-- `-z` -/
  | alive
  /-- `log (1 - e^(-z))` -/
  | found
  /-- `-log (1 - e^(-z))` -/
  | window

/-- `T(z)`. -/
noncomputable def ScaleKind.val : ScaleKind → ℝ → ℝ
  | .alive, z => -z
  | .found, z => log (1 - exp (-z))
  | .window, z => -log (1 - exp (-z))

/-- The derivative of `T` in `log z`. -/
noncomputable def ScaleKind.slope : ScaleKind → ℝ → ℝ
  | .alive, z => -z
  | .found, z => etaOf z
  | .window, z => -etaOf z

/-- The second derivative of `T` in `log z`. -/
noncomputable def ScaleKind.bend : ScaleKind → ℝ → ℝ
  | .alive, z => -z
  | .found, z => restOf z
  | .window, z => -restOf z

lemma ScaleKind.hasDeriv_val (k : ScaleKind) (y : ℝ) : HasDerivAt (fun y => k.val (exp y)) (k.slope (exp y)) y := by
  cases k with
  | alive => exact (hasDerivAt_exp y).neg
  | found => exact logFail_in_log y
  | window => exact (logFail_in_log y).neg

lemma ScaleKind.hasDeriv_slope (k : ScaleKind) (y : ℝ) : HasDerivAt (fun y => k.slope (exp y)) (k.bend (exp y)) y := by
  cases k with
  | alive => exact (hasDerivAt_exp y).neg
  | found => exact etaOf_in_log y
  | window => exact (etaOf_in_log y).neg

/-- The function of Theorem 11d. -/
structure CellSum (κ : Type*) where
  /-- the count in front of `log x` -/
  N : ℝ
  /-- the part that has no scale in it -/
  φ : ℝ × ℝ → ℝ
  /-- the kind of each `T_j` -/
  kind : κ → ScaleKind
  /-- its count -/
  n : κ → ℝ
  /-- the log of its stretch -/
  ζ : κ → ℝ × ℝ → ℝ

section Sums

variable {κ : Type*} [Fintype κ] (c : CellSum κ)

/-- `f(ω, x) = N log x + φ(ω) + ∑ n_j T_j(x e^(ζ_j(ω)))`. -/
noncomputable def CellSum.f (ω : ℝ × ℝ) (x : ℝ) : ℝ := c.N * log x + c.φ ω + ∑ j, c.n j * (c.kind j).val (x * exp (c.ζ j ω))

/-- `F = f(·, 1)`. -/
noncomputable def CellSum.F (ω : ℝ × ℝ) : ℝ := c.f ω 1

/-- `S = ∂f/∂x` at `x = 1` (`CellSum.slope_at_one`). -/
noncomputable def CellSum.S (ω : ℝ × ℝ) : ℝ := c.N + ∑ j, c.n j * (c.kind j).slope (exp (c.ζ j ω))

/-- The gradient of `F`, from the gradients `φ'` and `ζ'` of `φ` and the `ζ_j`. -/
noncomputable def CellSum.gradF (φ' : ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ) (ζ' : κ → ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ) (ω : ℝ × ℝ) : ℝ × ℝ →L[ℝ] ℝ :=
  φ' ω + ∑ j, (c.n j * (c.kind j).slope (exp (c.ζ j ω))) • ζ' j ω

/-- The gradient of `S`. -/
noncomputable def CellSum.gradS (ζ' : κ → ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ) (ω : ℝ × ℝ) : ℝ × ℝ →L[ℝ] ℝ :=
  ∑ j, (c.n j * (c.kind j).bend (exp (c.ζ j ω))) • ζ' j ω

/-- The second derivative of `F` in the directions `δ` and `δ'`, from those of `φ` and the `ζ_j`: `φ'' + ∑ n_j (T'(z) ζ'' + T''(z) ∇ζ ∇ζᵀ)`, the derivatives of `T` in `log z`. -/
noncomputable def CellSum.hessF (φ'' : ℝ × ℝ →L[ℝ] ℝ × ℝ →L[ℝ] ℝ) (ζ' : κ → ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ) (ζ'' : κ → ℝ × ℝ →L[ℝ] ℝ × ℝ →L[ℝ] ℝ) (ω δ δ' : ℝ × ℝ) : ℝ :=
  φ'' δ δ' + ∑ j, c.n j * ((c.kind j).slope (exp (c.ζ j ω)) * ζ'' j δ δ' + (c.kind j).bend (exp (c.ζ j ω)) * (ζ' j ω δ * ζ' j ω δ'))

/-! ### Theorem 11d (d) -/

variable {c}

lemma CellSum.F_eq (ω : ℝ × ℝ) : c.F ω = c.φ ω + ∑ j, c.n j * (c.kind j).val (exp (c.ζ j ω)) := by
  unfold CellSum.F CellSum.f; simp

/-- At `x > 0` the function and its slope in `x` are smooth; `x ∂f/∂x` is `N + ∑ n_j T_j'`, the derivative of `T` in `log z`. -/
lemma CellSum.hasDeriv_scale (ω : ℝ × ℝ) {x : ℝ} (hx : 0 < x) :
    HasDerivAt (c.f ω) ((c.N + ∑ j, c.n j * (c.kind j).slope (x * exp (c.ζ j ω))) / x) x := by
  have h1 : ∀ j, HasDerivAt (fun x => c.n j * (c.kind j).val (x * exp (c.ζ j ω))) (c.n j * ((c.kind j).slope (x * exp (c.ζ j ω)) / x)) x := fun j => by
    refine HasDerivAt.const_mul _ ?_
    have hz : ∀ y : ℝ, 0 < y → y * exp (c.ζ j ω) = exp (log y + c.ζ j ω) := fun y hy => by rw [exp_add, exp_log hy]
    have h2 := ((c.kind j).hasDeriv_val (log x + c.ζ j ω)).comp x ((hasDerivAt_log hx.ne').add_const (c.ζ j ω))
    rw [← hz x hx, ← div_eq_mul_inv] at h2
    refine h2.congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds hx] with y hy
    simp only [Function.comp_apply, hz y hy]
  have h3 := (((hasDerivAt_log hx.ne').const_mul c.N).add_const (c.φ ω)).add (HasDerivAt.fun_sum (u := Finset.univ) fun j _ => h1 j)
  refine h3.congr_deriv ?_
  rw [add_div, Finset.sum_div, div_eq_mul_inv]
  congr 1
  exact Finset.sum_congr rfl fun j _ => by ring

/-- **Theorem 11d (d)**: `S` is the slope in `x` at `1`: `N` and the sum of `n_j` times `-z`, `η` or `-η`. -/
theorem CellSum.slope_at_one (ω : ℝ × ℝ) : HasDerivAt (c.f ω) (c.S ω) 1 := by
  have := c.hasDeriv_scale ω one_pos
  simpa [CellSum.S] using this

/-- **Theorem 11d (d)**: the gradient of `F`, in which each `T_j` adds `n_j` times `-z ∇ζ`, `η ∇ζ` or `-η ∇ζ`. -/
theorem CellSum.hasGrad_F {Ω : Set (ℝ × ℝ)} {ω : ℝ × ℝ} {φ' : ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ} {ζ' : κ → ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ} (hφ : HasFDerivWithinAt c.φ (φ' ω) Ω ω)
    (hζ : ∀ j, HasFDerivWithinAt (c.ζ j) (ζ' j ω) Ω ω) : HasFDerivWithinAt c.F (c.gradF φ' ζ' ω) Ω ω := by
  have h1 : ∀ j, HasFDerivWithinAt (fun ω => c.n j * (c.kind j).val (exp (c.ζ j ω))) ((c.n j * (c.kind j).slope (exp (c.ζ j ω))) • ζ' j ω) Ω ω := fun j => by
    have h2 := (((c.kind j).hasDeriv_val (c.ζ j ω)).comp_hasFDerivWithinAt ω (hζ j)).const_mul (c.n j)
    rwa [smul_smul] at h2
  have h3 := hφ.add (HasFDerivWithinAt.fun_sum (u := Finset.univ) fun j _ => h1 j)
  exact h3.congr (fun ω _ => c.F_eq ω) (c.F_eq ω)

/-- **Theorem 11d (d)**: the gradient of `S`, with `-z ∇ζ`, `η₂ ∇ζ` and `-η₂ ∇ζ`. -/
theorem CellSum.hasGrad_S {Ω : Set (ℝ × ℝ)} {ω : ℝ × ℝ} {ζ' : κ → ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ} (hζ : ∀ j, HasFDerivWithinAt (c.ζ j) (ζ' j ω) Ω ω) :
    HasFDerivWithinAt c.S (c.gradS ζ' ω) Ω ω := by
  have h1 : ∀ j, HasFDerivWithinAt (fun ω => c.n j * (c.kind j).slope (exp (c.ζ j ω))) ((c.n j * (c.kind j).bend (exp (c.ζ j ω))) • ζ' j ω) Ω ω := fun j => by
    have h2 := (((c.kind j).hasDeriv_slope (c.ζ j ω)).comp_hasFDerivWithinAt ω (hζ j)).const_mul (c.n j)
    rwa [smul_smul] at h2
  exact (HasFDerivWithinAt.fun_sum (u := Finset.univ) fun j _ => h1 j).const_add c.N

/-- **Theorem 11d (d)**: the second derivative of `F`, in any two directions, where `φ` and the `ζ_j` have one: each `T_j` adds `n_j` times `-z (∇ζ ∇ζᵀ + ζ'')`, `η ζ'' + η₂ ∇ζ ∇ζᵀ` or minus this. -/
theorem CellSum.hasGrad_gradF {Ω : Set (ℝ × ℝ)} {ω : ℝ × ℝ} {φ' : ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ} {ζ' : κ → ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ} {φ'' : ℝ × ℝ →L[ℝ] ℝ × ℝ →L[ℝ] ℝ}
    {ζ'' : κ → ℝ × ℝ →L[ℝ] ℝ × ℝ →L[ℝ] ℝ} (hζ : ∀ j, HasFDerivWithinAt (c.ζ j) (ζ' j ω) Ω ω) (hφ' : HasFDerivWithinAt φ' φ'' Ω ω) (hζ' : ∀ j, HasFDerivWithinAt (ζ' j) (ζ'' j) Ω ω) :
    ∃ H : ℝ × ℝ →L[ℝ] ℝ × ℝ →L[ℝ] ℝ, HasFDerivWithinAt (c.gradF φ' ζ') H Ω ω ∧ ∀ δ δ', H δ δ' = c.hessF φ'' ζ' ζ'' ω δ δ' := by
  have h1 : ∀ j, HasFDerivWithinAt (fun ω => c.n j * (c.kind j).slope (exp (c.ζ j ω))) ((c.n j * (c.kind j).bend (exp (c.ζ j ω))) • ζ' j ω) Ω ω := fun j => by
    have h2 := (((c.kind j).hasDeriv_slope (c.ζ j ω)).comp_hasFDerivWithinAt ω (hζ j)).const_mul (c.n j)
    rwa [smul_smul] at h2
  refine ⟨_, hφ'.add (HasFDerivWithinAt.fun_sum (u := Finset.univ) fun j _ => (h1 j).smul (hζ' j)), fun δ δ' => ?_⟩
  simp [CellSum.hessF, _root_.add_apply, _root_.sum_apply]
  exact Finset.sum_congr rfl fun j _ => by ring

end Sums

/-! ## Along a segment -/

/-- `g` has the gradient `G` on `Ω`, and it is continuous there. -/
def GradOn (Ω : Set (ℝ × ℝ)) (g : ℝ × ℝ → ℝ) (G : ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ) : Prop := ContinuousOn G Ω ∧ ∀ ω ∈ Ω, HasFDerivWithinAt g (G ω) Ω ω

/-- The form `δᵀ K δ` of the symmetric matrix with the entries `K = (K₁₁, K₁₂, K₂₂)`. -/
def quadForm (K : ℝ × ℝ × ℝ) (δ : ℝ × ℝ) : ℝ := K.1 * δ.1 ^ 2 + 2 * K.2.1 * (δ.1 * δ.2) + K.2.2 * δ.2 ^ 2

section Segment

variable {Ω : Set (ℝ × ℝ)} {g : ℝ × ℝ → ℝ} {G : ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ} {ω0 ω : ℝ × ℝ}

lemma seg_mem (hΩ : Convex ℝ Ω) (h0 : ω0 ∈ Ω) (h : ω ∈ Ω) {t : ℝ} (ht : t ∈ Icc (0:ℝ) 1) : ω0 + t • (ω - ω0) ∈ Ω := hΩ.add_smul_sub_mem h0 h ht

lemma line_deriv (ω0 δ : ℝ × ℝ) (t : ℝ) : HasDerivAt (fun t : ℝ => ω0 + t • δ) δ t := by
  have h := ((hasDerivAt_id t).smul_const δ).const_add ω0
  rwa [one_smul] at h

lemma seg_deriv (hΩ : Convex ℝ Ω) (h0 : ω0 ∈ Ω) (h : ω ∈ Ω) (hG : ∀ ω ∈ Ω, HasFDerivWithinAt g (G ω) Ω ω) {t : ℝ} (ht : t ∈ Icc (0:ℝ) 1) :
    HasDerivWithinAt (fun t : ℝ => g (ω0 + t • (ω - ω0))) (G (ω0 + t • (ω - ω0)) (ω - ω0)) (Icc 0 1) t := by
  have hm : MapsTo (fun t : ℝ => ω0 + t • (ω - ω0)) (Icc 0 1) Ω := fun u hu => seg_mem hΩ h0 h hu
  have h1 := hG _ (seg_mem hΩ h0 h ht)
  exact HasFDerivWithinAt.comp_hasDerivWithinAt (f := fun t : ℝ => ω0 + t • (ω - ω0)) t h1 (line_deriv ω0 (ω - ω0) t).hasDerivWithinAt hm

lemma seg_deriv_in (hΩ : Convex ℝ Ω) (h0 : ω0 ∈ Ω) (h : ω ∈ Ω) (hG : ∀ ω ∈ Ω, HasFDerivWithinAt g (G ω) Ω ω) {t : ℝ} (ht : t ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (fun t : ℝ => g (ω0 + t • (ω - ω0))) (G (ω0 + t • (ω - ω0)) (ω - ω0)) t :=
  (seg_deriv hΩ h0 h hG (Ioo_subset_Icc_self ht)).hasDerivAt (Icc_mem_nhds ht.1 ht.2)

/-- Inside a segment the second derivative along it is the second derivative of `g`, twice in the direction of the segment. -/
lemma seg_second (hΩ : Convex ℝ Ω) (h0 : ω0 ∈ Ω) (h : ω ∈ Ω) (hG : ∀ ω ∈ Ω, HasFDerivWithinAt g (G ω) Ω ω) {t : ℝ} (ht : t ∈ Ioo (0:ℝ) 1) {H : ℝ × ℝ →L[ℝ] ℝ × ℝ →L[ℝ] ℝ}
    (hH : HasFDerivWithinAt G H Ω (ω0 + t • (ω - ω0))) : HasDerivAt (deriv fun t : ℝ => g (ω0 + t • (ω - ω0))) (H (ω - ω0) (ω - ω0)) t := by
  have hm : MapsTo (fun t : ℝ => ω0 + t • (ω - ω0)) (Icc 0 1) Ω := fun u hu => seg_mem hΩ h0 h hu
  have h1 : HasDerivWithinAt (fun u : ℝ => G (ω0 + u • (ω - ω0))) (H (ω - ω0)) (Icc 0 1) t :=
    HasFDerivWithinAt.comp_hasDerivWithinAt (f := fun t : ℝ => ω0 + t • (ω - ω0)) t hH (line_deriv ω0 (ω - ω0) t).hasDerivWithinAt hm
  have h2 := (h1.clm_apply (hasDerivWithinAt_const t (Icc (0:ℝ) 1) (ω - ω0))).hasDerivAt (Icc_mem_nhds ht.1 ht.2)
  have h3 : HasDerivAt (fun u : ℝ => G (ω0 + u • (ω - ω0)) (ω - ω0)) (H (ω - ω0) (ω - ω0)) t := by simpa using h2
  refine h3.congr_of_eventuallyEq ?_
  filter_upwards [Ioo_mem_nhds ht.1 ht.2] with u hu
  exact (seg_deriv_in hΩ h0 h hG hu).deriv

end Segment

/-- A continuous function whose slope is at most `0`, but for finitely many points, does not rise. -/
lemma falls_off_finite (E : Finset ℝ) : ∀ {h : ℝ → ℝ} {a b : ℝ}, a ≤ b → ContinuousOn h (Icc a b) → (∀ t ∈ Ioo a b, t ∉ E → ∃ d ≤ 0, HasDerivAt h d t) → h b ≤ h a := by
  classical
  induction E using Finset.induction_on with
  | empty =>
    intro h a b hab hc hd
    refine antitoneOn_of_deriv_nonpos (convex_Icc a b) hc ?_ ?_ (left_mem_Icc.mpr hab) (right_mem_Icc.mpr hab) hab
    · rw [interior_Icc]; exact fun t ht => (hd t ht (Finset.notMem_empty t)).choose_spec.2.differentiableAt.differentiableWithinAt
    · rw [interior_Icc]
      intro t ht
      obtain ⟨d, h1, h2⟩ := hd t ht (Finset.notMem_empty t)
      rw [h2.deriv]; exact h1
  | insert e E he ih =>
    intro h a b hab hc hd
    by_cases hin : e ∈ Ioo a b
    · have h1 : h e ≤ h a := ih hin.1.le (hc.mono (Icc_subset_Icc_right hin.2.le)) fun t ht hE =>
        hd t ⟨ht.1, ht.2.trans hin.2⟩ (by rw [Finset.mem_insert, not_or]; exact ⟨ht.2.ne, hE⟩)
      have h2 : h b ≤ h e := ih hin.2.le (hc.mono (Icc_subset_Icc_left hin.1.le)) fun t ht hE =>
        hd t ⟨hin.1.trans ht.1, ht.2⟩ (by rw [Finset.mem_insert, not_or]; exact ⟨ht.1.ne', hE⟩)
      exact h2.trans h1
    · exact ih hab hc fun t ht hE => hd t ht (by rw [Finset.mem_insert, not_or]; exact ⟨fun h => hin (h ▸ ht), hE⟩)

/-- On `[0, 1]`: where the second derivative is at most `M`, but for finitely many points, the function is at most the parabola with `M` that touches it at `0`. -/
lemma below_parabola_off {g g' : ℝ → ℝ} {M : ℝ} (E : Finset ℝ) (hc : ContinuousOn g' (Icc 0 1)) (hg : ∀ t ∈ Icc (0:ℝ) 1, HasDerivWithinAt g (g' t) (Icc 0 1) t)
    (h2 : ∀ t ∈ Ioo (0:ℝ) 1, t ∉ E → ∃ b ≤ M, HasDerivAt g' b t) : g 1 ≤ g 0 + g' 0 + M / 2 := by
  have slope : ∀ t ∈ Icc (0:ℝ) 1, g' t ≤ g' 0 + M * t := by
    intro t ht
    have := falls_off_finite E (h := fun t => g' t - M * t) ht.1 ((hc.mono (Icc_subset_Icc_right ht.2)).sub (continuous_const.mul continuous_id).continuousOn) fun u hu hE => by
      obtain ⟨b, h3, h4⟩ := h2 u ⟨hu.1, hu.2.trans_le ht.2⟩ hE
      exact ⟨b - M, by linarith, (h4.sub ((hasDerivAt_id u).const_mul M)).congr_deriv (by ring)⟩
    simp only [mul_zero, sub_zero] at this
    linarith
  have hgc : ContinuousOn g (Icc 0 1) := fun t ht => (hg t ht).continuousWithinAt
  have := falls_off_finite ∅ (h := fun t => g t - g' 0 * t - M * t ^ 2 / 2) zero_le_one
    ((hgc.sub (continuous_const.mul continuous_id).continuousOn).sub (by fun_prop)) fun u hu _ => by
      have h3 := (hg u (Ioo_subset_Icc_self hu)).hasDerivAt (Icc_mem_nhds hu.1 hu.2)
      have h4 : HasDerivAt (fun t : ℝ => M * t ^ 2 / 2) (M * u) u := (((hasDerivAt_pow 2 u).const_mul M).div_const 2).congr_deriv (by simp; ring)
      exact ⟨_, by linarith [slope u (Ioo_subset_Icc_self hu)], (h3.sub ((hasDerivAt_id u).const_mul (g' 0))).sub h4⟩
  norm_num at this
  linarith

/-! ## Theorem 11d (a) to (c) -/

section Ceiling

variable {κ : Type*} [Fintype κ] {c : CellSum κ} {lo hi ω0 : ℝ × ℝ} {φ' : ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ} {ζ' : κ → ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ} {𝒦 : Set (ℝ × ℝ × ℝ)}

/-- Along every segment in `Ω` from `ω0` the second derivative of `F` is, at all but finitely many points, at most a `δᵀ K δ` with `K` in `𝒦`, `δ` the direction of the segment. -/
def CellSum.BendsWithin (c : CellSum κ) (Ω : Set (ℝ × ℝ)) (ω0 : ℝ × ℝ) (𝒦 : Set (ℝ × ℝ × ℝ)) : Prop :=
  ∀ ω ∈ Ω, ∃ E : Finset ℝ, ∀ t ∈ Ioo (0:ℝ) 1, t ∉ E → ∃ b, HasDerivAt (deriv fun t : ℝ => c.F (ω0 + t • (ω - ω0))) b t ∧ ∃ K ∈ 𝒦, b ≤ quadForm K (ω - ω0)

/-- **Theorem 11d (d)**, as (a) asks it: at a point of a segment where `φ` and the `ζ_j` have second derivatives, the second derivative of `F` along the segment is `hessF`, twice in its direction. -/
theorem CellSum.second_along {Ω : Set (ℝ × ℝ)} (hΩ : Convex ℝ Ω) (hφ : GradOn Ω c.φ φ') (hζ : ∀ j, GradOn Ω (c.ζ j) (ζ' j)) (h0 : ω0 ∈ Ω) {ω : ℝ × ℝ} (h : ω ∈ Ω) {t : ℝ} (ht : t ∈ Ioo (0:ℝ) 1)
    {φ'' : ℝ × ℝ →L[ℝ] ℝ × ℝ →L[ℝ] ℝ} {ζ'' : κ → ℝ × ℝ →L[ℝ] ℝ × ℝ →L[ℝ] ℝ} (hφ2 : HasFDerivWithinAt φ' φ'' Ω (ω0 + t • (ω - ω0)))
    (hζ2 : ∀ j, HasFDerivWithinAt (ζ' j) (ζ'' j) Ω (ω0 + t • (ω - ω0))) :
    HasDerivAt (deriv fun t : ℝ => c.F (ω0 + t • (ω - ω0))) (c.hessF φ'' ζ' ζ'' (ω0 + t • (ω - ω0)) (ω - ω0) (ω - ω0)) t := by
  have hin := seg_mem hΩ h0 h (Ioo_subset_Icc_self ht)
  obtain ⟨H, h1, h2⟩ := CellSum.hasGrad_gradF (c := c) (fun j => (hζ j).2 _ hin) hφ2 hζ2
  rw [← h2]
  exact seg_second hΩ h0 h (fun ω hω => CellSum.hasGrad_F (hφ.2 ω hω) fun j => (hζ j).2 ω hω) ht h1

/-- The value at `x = 1`, from the point `ω0`: for a number `B` with `D δ + δᵀ K δ / 2 ≤ B` for each `K`, `F(ω) ≤ F(ω0) + B`. -/
lemma CellSum.at_one (hφ : GradOn (Icc lo hi) c.φ φ') (hζ : ∀ j, GradOn (Icc lo hi) (c.ζ j) (ζ' j)) (h0 : ω0 ∈ Icc lo hi) (hK : c.BendsWithin (Icc lo hi) ω0 𝒦) {ω : ℝ × ℝ} (h : ω ∈ Icc lo hi)
    {B : ℝ} (hB : ∀ K ∈ 𝒦, c.gradF φ' ζ' ω0 (ω - ω0) + quadForm K (ω - ω0) / 2 ≤ B) : c.F ω ≤ c.F ω0 + B := by
  have hΩ : Convex ℝ (Icc lo hi) := convex_Icc lo hi
  have hF : ∀ ω ∈ Icc lo hi, HasFDerivWithinAt c.F (c.gradF φ' ζ' ω) (Icc lo hi) ω := fun ω hω => CellSum.hasGrad_F (hφ.2 ω hω) fun j => (hζ j).2 ω hω
  have hFc : ContinuousOn (c.gradF φ' ζ') (Icc lo hi) := by
    have h1 : ∀ j, ContinuousOn (fun ω => c.n j * (c.kind j).slope (exp (c.ζ j ω))) (Icc lo hi) := fun j => by
      have h2 : Continuous fun y => (c.kind j).slope (exp y) := continuous_iff_continuousAt.mpr fun y => ((c.kind j).hasDeriv_slope y).continuousAt
      have h3 : ContinuousOn (c.ζ j) (Icc lo hi) := fun ω hω => ((hζ j).2 ω hω).continuousWithinAt
      exact continuousOn_const.mul (h2.comp_continuousOn h3)
    exact hφ.1.add (continuousOn_finsetSum _ fun j _ => (h1 j).smul (hζ j).1)
  obtain ⟨E, hE⟩ := hK ω h
  have hline : ContinuousOn (fun t : ℝ => ω0 + t • (ω - ω0)) (Icc 0 1) := by fun_prop
  have hm : MapsTo (fun t : ℝ => ω0 + t • (ω - ω0)) (Icc 0 1) (Icc lo hi) := fun u hu => seg_mem hΩ h0 h hu
  have hcomp : ContinuousOn (fun t : ℝ => c.gradF φ' ζ' (ω0 + t • (ω - ω0))) (Icc 0 1) := ContinuousOn.comp (f := fun t : ℝ => ω0 + t • (ω - ω0)) hFc hline hm
  have hcont : ContinuousOn (fun t : ℝ => c.gradF φ' ζ' (ω0 + t • (ω - ω0)) (ω - ω0)) (Icc 0 1) := hcomp.clm_apply continuousOn_const
  have := below_parabola_off (g := fun t : ℝ => c.F (ω0 + t • (ω - ω0))) (g' := fun t => c.gradF φ' ζ' (ω0 + t • (ω - ω0)) (ω - ω0)) (M := 2 * (B - c.gradF φ' ζ' ω0 (ω - ω0))) E
    hcont (fun t ht => seg_deriv hΩ h0 h hF ht) fun t ht htE => by
      obtain ⟨b, h1, K, hKm, h2⟩ := hE t ht htE
      refine ⟨b, by linarith [hB K hKm], h1.congr_of_eventuallyEq ?_⟩
      filter_upwards [Ioo_mem_nhds ht.1 ht.2] with u hu
      exact (seg_deriv_in hΩ h0 h hF hu).deriv.symm
  simp only [one_smul, zero_smul, add_zero, add_sub_cancel] at this
  linarith

omit [Fintype κ] in
lemma pair_bound {L : ℝ × ℝ →L[ℝ] ℝ} {κ₁ κ₂ : ℝ} (h1 : |L (1, 0)| ≤ κ₁) (h2 : |L (0, 1)| ≤ κ₂) (δ : ℝ × ℝ) : |L δ| ≤ κ₁ * |δ.1| + κ₂ * |δ.2| := by
  have e : L δ = δ.1 * L (1, 0) + δ.2 * L (0, 1) := by
    have h : δ = δ.1 • ((1:ℝ), (0:ℝ)) + δ.2 • ((0:ℝ), (1:ℝ)) := by ext <;> simp
    conv_lhs => rw [h]
    rw [map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
  rw [e]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul]
  nlinarith [mul_le_mul_of_nonneg_left h1 (abs_nonneg δ.1), mul_le_mul_of_nonneg_left h2 (abs_nonneg δ.2)]

/-- How far `S` can be from `S(ω0)`. -/
lemma CellSum.slope_from (hζ : ∀ j, GradOn (Icc lo hi) (c.ζ j) (ζ' j)) (h0 : ω0 ∈ Icc lo hi) {κ₁ κ₂ : ℝ}
    (hκ : ∀ ω ∈ Icc lo hi, |c.gradS ζ' ω (1, 0)| ≤ κ₁ ∧ |c.gradS ζ' ω (0, 1)| ≤ κ₂) {ω : ℝ × ℝ} (h : ω ∈ Icc lo hi) :
    |c.S ω| ≤ |c.S ω0| + κ₁ * |(ω - ω0).1| + κ₂ * |(ω - ω0).2| := by
  have hΩ : Convex ℝ (Icc lo hi) := convex_Icc lo hi
  have hS : ∀ ω ∈ Icc lo hi, HasFDerivWithinAt c.S (c.gradS ζ' ω) (Icc lo hi) ω := fun ω hω => CellSum.hasGrad_S fun j => (hζ j).2 ω hω
  have hb : ∀ t ∈ Ico (0:ℝ) 1, ‖c.gradS ζ' (ω0 + t • (ω - ω0)) (ω - ω0)‖ ≤ κ₁ * |(ω - ω0).1| + κ₂ * |(ω - ω0).2| := fun t ht => by
    obtain ⟨h1, h2⟩ := hκ _ (seg_mem hΩ h0 h (Ico_subset_Icc_self ht))
    rw [norm_eq_abs]
    exact pair_bound h1 h2 (ω - ω0)
  have h3 := norm_image_sub_le_of_norm_deriv_le_segment_01' (f := fun t : ℝ => c.S (ω0 + t • (ω - ω0))) (fun t ht => seg_deriv hΩ h0 h hS ht) hb
  simp only [one_smul, zero_smul, add_zero, add_sub_cancel, norm_eq_abs] at h3
  have := abs_sub_abs_le_abs_sub (c.S ω) (c.S ω0)
  linarith

/-- The second derivative of `f` in `x`. -/
lemma CellSum.hasDeriv_scale2 (ω : ℝ × ℝ) {x : ℝ} (hx : 0 < x) :
    HasDerivAt (fun x => (c.N + ∑ j, c.n j * (c.kind j).slope (x * exp (c.ζ j ω))) / x)
      ((∑ j, c.n j * (c.kind j).bend (x * exp (c.ζ j ω)) - (c.N + ∑ j, c.n j * (c.kind j).slope (x * exp (c.ζ j ω)))) / x ^ 2) x := by
  have h1 : ∀ j, HasDerivAt (fun x => c.n j * (c.kind j).slope (x * exp (c.ζ j ω))) (c.n j * ((c.kind j).bend (x * exp (c.ζ j ω)) / x)) x := fun j => by
    refine HasDerivAt.const_mul _ ?_
    have hz : ∀ y : ℝ, 0 < y → y * exp (c.ζ j ω) = exp (log y + c.ζ j ω) := fun y hy => by rw [exp_add, exp_log hy]
    have h2 := ((c.kind j).hasDeriv_slope (log x + c.ζ j ω)).comp x ((hasDerivAt_log hx.ne').add_const (c.ζ j ω))
    rw [← hz x hx, ← div_eq_mul_inv] at h2
    refine h2.congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds hx] with y hy
    simp only [Function.comp_apply, hz y hy]
  have h3 := ((HasDerivAt.fun_sum (u := Finset.univ) fun j _ => h1 j).const_add c.N).div (hasDerivAt_id x) hx.ne'
  refine h3.congr_deriv ?_
  have e : (∑ j, c.n j * ((c.kind j).bend (x * exp (c.ζ j ω)) / x)) * x = ∑ j, c.n j * (c.kind j).bend (x * exp (c.ζ j ω)) := by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by field_simp
  simp only [id, mul_one]
  rw [e]

lemma CellSum.deriv_scale (ω : ℝ × ℝ) {x : ℝ} (hx : 0 < x) : deriv (c.f ω) x = (c.N + ∑ j, c.n j * (c.kind j).slope (x * exp (c.ζ j ω))) / x := (c.hasDeriv_scale ω hx).deriv

lemma CellSum.deriv_scale2 (ω : ℝ × ℝ) {x : ℝ} (hx : 0 < x) : deriv (deriv (c.f ω)) x =
    (∑ j, c.n j * (c.kind j).bend (x * exp (c.ζ j ω)) - (c.N + ∑ j, c.n j * (c.kind j).slope (x * exp (c.ζ j ω)))) / x ^ 2 := by
  have e : deriv (c.f ω) =ᶠ[𝓝 x] fun x => (c.N + ∑ j, c.n j * (c.kind j).slope (x * exp (c.ζ j ω))) / x := by
    filter_upwards [Ioi_mem_nhds hx] with y hy using c.deriv_scale ω hy
  rw [e.deriv_eq, (c.hasDeriv_scale2 ω hx).deriv]

/-- What the scale can add, by the slope at `1` and the least curvature near it. -/
lemma CellSum.scale_gain {ω : ℝ × ℝ} (hconc : ConcaveOn ℝ (Ioi 0) (c.f ω)) {μ ρ : ℝ} (hμ : 0 < μ) (hcurve : ∀ x, 0 < x → |x - 1| ≤ ρ → μ ≤ -deriv (deriv (c.f ω)) x)
    (near : |c.S ω| ≤ ρ * μ ∨ 1 ≤ ρ ∧ c.S ω ≤ ρ * μ) {x : ℝ} (hx : 0 < x) : c.f ω x ≤ c.F ω + c.S ω ^ 2 / (2 * μ) := by
  have h1 : ∀ x, 0 < x → HasDerivAt (c.f ω) (deriv (c.f ω) x) x := fun x hx => by rw [c.deriv_scale ω hx]; exact c.hasDeriv_scale ω hx
  have h2 : ∀ x, 0 < x → HasDerivAt (deriv (c.f ω)) (deriv (deriv (c.f ω)) x) x := fun x hx => by
    rw [c.deriv_scale2 ω hx]
    refine (c.hasDeriv_scale2 ω hx).congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds hx] with y hy using c.deriv_scale ω hy
  have hS : deriv (c.f ω) 1 = c.S ω := (c.slope_at_one ω).deriv
  have hb : ∀ x, 0 < x → |x - 1| ≤ ρ → deriv (deriv (c.f ω)) x ≤ -μ := fun x hx h => by linarith [hcurve x hx h]
  by_cases hn : |c.S ω| ≤ ρ * μ
  · have := gain_any hμ hconc h1 h2 hb (s := |c.S ω|) (by rw [hS]) hn hx
    rwa [sq_abs] at this
  · obtain ⟨hρ, hS2⟩ := near.resolve_left hn
    have hneg : c.S ω < 0 := by
      by_contra hcon
      rw [abs_of_nonneg (not_lt.mp hcon)] at hn
      exact hn hS2
    have hsq : 0 ≤ c.S ω ^ 2 / (2 * μ) := by positivity
    rcases le_or_gt x 1 with hx1 | hx1
    · have hI : Convex ℝ (Ioc (0:ℝ) 1) := convex_Ioc 0 1
      have := below_parabola hI (right_mem_Ioc.mpr one_pos) (show x ∈ Ioc (0:ℝ) 1 from ⟨hx, hx1⟩) (fun y hy => h1 y hy.1) (fun y hy => h2 y hy.1)
        fun y hy => hb y hy.1 (by rw [abs_sub_comm, abs_of_nonneg (by linarith [hy.2])]; linarith [hy.1])
      rw [hS] at this
      have h6 : c.S ω * (x - 1) + -μ * (x - 1) ^ 2 / 2 ≤ c.S ω ^ 2 / (2 * μ) := by
        rw [le_div_iff₀ (by positivity)]
        nlinarith [sq_nonneg (μ * (x - 1) - c.S ω)]
      unfold CellSum.F
      linarith
    · have h4 := hconc.slope_le_of_hasDerivAt (mem_Ioi.mpr one_pos) (mem_Ioi.mpr hx) hx1 (h1 1 one_pos)
      rw [slope_def_field, div_le_iff₀ (by linarith), hS] at h4
      unfold CellSum.F
      nlinarith

/-- **Theorem 11d (a): a ceiling on a cell.** `Ω` is the rectangle `Icc lo hi`, `D` the gradient `gradF` of `F` at `ω0`, and `C` is at least each
`D δ + δᵀ K δ / 2 + (|S₀| + κ₁ |δ₁| + κ₂ |δ₂|)² / (2 μ)`. -/
theorem cell_ceiling (hconc : ∀ ω ∈ Icc lo hi, ConcaveOn ℝ (Ioi 0) (c.f ω)) (hφ : GradOn (Icc lo hi) c.φ φ') (hζ : ∀ j, GradOn (Icc lo hi) (c.ζ j) (ζ' j)) (h0 : ω0 ∈ Icc lo hi)
    (hK : c.BendsWithin (Icc lo hi) ω0 𝒦) {κ₁ κ₂ : ℝ} (hκ : ∀ ω ∈ Icc lo hi, |c.gradS ζ' ω (1, 0)| ≤ κ₁ ∧ |c.gradS ζ' ω (0, 1)| ≤ κ₂) {μ ρ : ℝ} (hμ : 0 < μ)
    (hcurve : ∀ ω ∈ Icc lo hi, ∀ x, 0 < x → |x - 1| ≤ ρ → μ ≤ -deriv (deriv (c.f ω)) x)
    (near : (∀ ω ∈ Icc lo hi, |c.S ω| ≤ ρ * μ) ∨ 1 ≤ ρ ∧ ∀ ω ∈ Icc lo hi, c.S ω ≤ ρ * μ) {C : ℝ}
    (hC : ∀ ω ∈ Icc lo hi, ∀ K ∈ 𝒦, c.gradF φ' ζ' ω0 (ω - ω0) + quadForm K (ω - ω0) / 2 + (|c.S ω0| + κ₁ * |(ω - ω0).1| + κ₂ * |(ω - ω0).2|) ^ 2 / (2 * μ) ≤ C) :
    ∀ ω ∈ Icc lo hi, ∀ x, 0 < x → c.f ω x ≤ c.F ω0 + C := by
  intro ω h x hx
  have h1 := c.scale_gain (hconc ω h) hμ (hcurve ω h) (near.imp (fun n => n ω h) fun n => ⟨n.1, n.2 ω h⟩) hx
  have h2 := CellSum.at_one hφ hζ h0 hK h (B := C - (|c.S ω0| + κ₁ * |(ω - ω0).1| + κ₂ * |(ω - ω0).2|) ^ 2 / (2 * μ)) fun K hKm => by linarith [hC ω h K hKm]
  have h3 := CellSum.slope_from hζ h0 hκ h
  have h4 : c.S ω ^ 2 / (2 * μ) ≤ (|c.S ω0| + κ₁ * |(ω - ω0).1| + κ₂ * |(ω - ω0).2|) ^ 2 / (2 * μ) := by
    gcongr ?_ / _
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) h3 2
  linarith

/-- **Theorem 11d (b).** Where the slope in the scale is not above `0` on the cell. `B` is at least each `D δ + δᵀ K δ / 2`, and `E` at least each `-S`. -/
theorem cell_ceiling_falling (hconc : ∀ ω ∈ Icc lo hi, ConcaveOn ℝ (Ioi 0) (c.f ω)) (hφ : GradOn (Icc lo hi) c.φ φ') (hζ : ∀ j, GradOn (Icc lo hi) (c.ζ j) (ζ' j)) (h0 : ω0 ∈ Icc lo hi)
    (hK : c.BendsWithin (Icc lo hi) ω0 𝒦) (hS : ∀ ω ∈ Icc lo hi, c.S ω ≤ 0) {B E : ℝ} (hB : ∀ ω ∈ Icc lo hi, ∀ K ∈ 𝒦, c.gradF φ' ζ' ω0 (ω - ω0) + quadForm K (ω - ω0) / 2 ≤ B)
    (hE : ∀ ω ∈ Icc lo hi, -c.S ω ≤ E) : ∀ ω ∈ Icc lo hi, ∀ x, 0 < x → c.f ω x ≤ c.F ω0 + B + E := by
  intro ω h x hx
  have h1 := gain_falling (hconc ω h) (c.slope_at_one ω) (hS ω h) (d := E) (by linarith [hE ω h]) hx
  have h2 := CellSum.at_one hφ hζ h0 hK h (hB ω h)
  unfold CellSum.F at h2 ⊢
  linarith

end Ceiling

/-- A concave function of `x > 0` whose slope is known at some multiples of `1`. -/
lemma steps_gain {g g' : ℝ → ℝ} (hc : ConcaveOn ℝ (Ioi 0) g) (hd : ∀ x, 0 < x → HasDerivAt g (g' x) x) {m k : ℕ} {x y u v : ℕ → ℝ} (hx0 : x 0 = 1) (hx : ∀ i < m, x i < x (i + 1))
    (hy0 : y 0 = 1) (hy : ∀ i < k, y (i + 1) < y i) (hyk : y k = 0) (hu : ∀ i < m, 0 ≤ u i ∧ x i * g' (x i) ≤ u i) (hv : ∀ i < k, 0 ≤ v i ∧ -(y i * g' (y i)) ≤ v i) (hend : g' (x m) ≤ 0)
    {t : ℝ} (ht : 0 < t) : g t ≤ g 1 + max (∑ i ∈ Finset.range m, u i * ((x (i + 1) - x i) / x i)) (∑ i ∈ Finset.range k, v i * ((y i - y (i + 1)) / y i)) := by
  have tangent : ∀ s t, 0 < s → 0 < t → g t ≤ g s + g' s * (t - s) := fun s t hs ht => by
    rcases lt_trichotomy t s with h | rfl | h
    · have h4 := hc.le_slope_of_hasDerivAt (mem_Ioi.mpr ht) (mem_Ioi.mpr hs) h (hd s hs)
      rw [slope_def_field, le_div_iff₀ (by linarith)] at h4
      linarith
    · simp
    · have h4 := hc.slope_le_of_hasDerivAt (mem_Ioi.mpr hs) (mem_Ioi.mpr ht) h (hd s hs)
      rw [slope_def_field, div_le_iff₀ (by linarith)] at h4
      linarith
  have up : ∀ i ≤ m, 1 ≤ x i ∧ ∀ t ∈ Icc 1 (x i), g t ≤ g 1 + ∑ j ∈ Finset.range i, u j * ((x (j + 1) - x j) / x j) := by
    intro i
    induction i with
    | zero =>
      refine fun _ => ⟨hx0.ge, fun t ht => ?_⟩
      have : t = 1 := le_antisymm (ht.2.trans hx0.le) ht.1
      simp [this]
    | succ i ih =>
      intro hi
      obtain ⟨h1, h2⟩ := ih (by omega)
      have hlt := hx i (by omega)
      obtain ⟨u0, u1⟩ := hu i (by omega)
      have hpos : 0 < x i := by linarith
      have hstep : 0 ≤ u i * ((x (i + 1) - x i) / x i) := mul_nonneg u0 (div_nonneg (by linarith) hpos.le)
      refine ⟨by linarith, fun t ht => ?_⟩
      rw [Finset.sum_range_succ]
      rcases le_or_gt t (x i) with hti | hti
      · linarith [h2 t ⟨ht.1, hti⟩]
      · have h3 := tangent (x i) t hpos (by linarith)
        have h4 := h2 (x i) ⟨h1, le_rfl⟩
        have h5 : g' (x i) ≤ u i / x i := by rw [le_div_iff₀ hpos]; linarith
        have h6 : g' (x i) * (t - x i) ≤ u i / x i * (x (i + 1) - x i) :=
          (mul_le_mul_of_nonneg_right h5 (by linarith)).trans (mul_le_mul_of_nonneg_left (by linarith [ht.2]) (div_nonneg u0 hpos.le))
        have e : u i / x i * (x (i + 1) - x i) = u i * ((x (i + 1) - x i) / x i) := by ring
        linarith
  have hyle : ∀ i ≤ k, y i ≤ 1 := by
    intro i
    induction i with
    | zero => exact fun _ => hy0.le
    | succ i ih => exact fun hi => (hy i (by omega)).le.trans (ih (by omega))
  have hypos : ∀ i < k, 0 < y i := by
    have : ∀ j i, i + j = k → 0 < j → 0 < y i := by
      intro j
      induction j with
      | zero => intro i _ h; omega
      | succ j ih =>
        intro i hi _
        rcases Nat.eq_zero_or_pos j with rfl | hj
        · have := hy i (by omega)
          rw [show i + 1 = k by omega, hyk] at this
          exact this
        · exact (ih (i + 1) (by omega) hj).trans (hy i (by omega))
    exact fun i hi => this (k - i) i (by omega) (by omega)
  have down : ∀ i ≤ k, ∀ t, 0 < t → t ∈ Icc (y i) 1 → g t ≤ g 1 + ∑ j ∈ Finset.range i, v j * ((y j - y (j + 1)) / y j) := by
    intro i
    induction i with
    | zero =>
      refine fun _ t _ ht => ?_
      have : t = 1 := le_antisymm ht.2 (hy0.ge.trans ht.1)
      simp [this]
    | succ i ih =>
      intro hi t ht0 ht
      have h2 := ih (by omega)
      have hlt := hy i (by omega)
      obtain ⟨v0, v1⟩ := hv i (by omega)
      have hpos := hypos i (by omega)
      have hstep : 0 ≤ v i * ((y i - y (i + 1)) / y i) := mul_nonneg v0 (div_nonneg (by linarith) hpos.le)
      rw [Finset.sum_range_succ]
      rcases le_or_gt (y i) t with hti | hti
      · linarith [h2 t ht0 ⟨hti, ht.2⟩]
      · have h3 := tangent (y i) t hpos ht0
        have h4 := h2 (y i) hpos ⟨le_rfl, hyle i (by omega)⟩
        have h5 : -g' (y i) ≤ v i / y i := by rw [le_div_iff₀ hpos]; linarith
        have h6 : -g' (y i) * (y i - t) ≤ v i / y i * (y i - y (i + 1)) :=
          (mul_le_mul_of_nonneg_right h5 (by linarith)).trans (mul_le_mul_of_nonneg_left (by linarith [ht.1]) (div_nonneg v0 hpos.le))
        have e : v i / y i * (y i - y (i + 1)) = v i * ((y i - y (i + 1)) / y i) := by ring
        linarith
  rcases le_or_gt t 1 with h1 | h1
  · have := down k le_rfl t ht ⟨by rw [hyk]; exact ht.le, h1⟩
    exact this.trans (by linarith [le_max_right (∑ i ∈ Finset.range m, u i * ((x (i + 1) - x i) / x i)) (∑ i ∈ Finset.range k, v i * ((y i - y (i + 1)) / y i))])
  · obtain ⟨hm1, hm⟩ := up m le_rfl
    have key : g t ≤ g 1 + ∑ j ∈ Finset.range m, u j * ((x (j + 1) - x j) / x j) := by
      rcases le_or_gt t (x m) with h2 | h2
      · exact hm t ⟨h1.le, h2⟩
      · have h3 := tangent (x m) t (by linarith) ht
        have h4 := hm (x m) ⟨hm1, le_rfl⟩
        have h5 := mul_nonpos_of_nonpos_of_nonneg hend (show 0 ≤ t - x m by linarith)
        linarith
    exact key.trans (by linarith [le_max_left (∑ i ∈ Finset.range m, u i * ((x (i + 1) - x i) / x i)) (∑ i ∈ Finset.range k, v i * ((y i - y (i + 1)) / y i))])

section Ceiling

variable {κ : Type*} [Fintype κ] {c : CellSum κ} {lo hi ω0 : ℝ × ℝ} {φ' : ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ} {ζ' : κ → ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ} {𝒦 : Set (ℝ × ℝ × ℝ)}

/-- **Theorem 11d (c).** The slope in the scale is bounded at some multiples of it: `1 = x₀ < x₁ < … < x_m`, `1 = y₀ > y₁ > … > y_k = 0`. `B` is at least each `D δ + δᵀ K δ / 2`. -/
theorem cell_ceiling_steps (hconc : ∀ ω ∈ Icc lo hi, ConcaveOn ℝ (Ioi 0) (c.f ω)) (hφ : GradOn (Icc lo hi) c.φ φ') (hζ : ∀ j, GradOn (Icc lo hi) (c.ζ j) (ζ' j)) (h0 : ω0 ∈ Icc lo hi)
    (hK : c.BendsWithin (Icc lo hi) ω0 𝒦) {m k : ℕ} {x y u v : ℕ → ℝ} (hx0 : x 0 = 1) (hx : ∀ i < m, x i < x (i + 1)) (hy0 : y 0 = 1) (hy : ∀ i < k, y (i + 1) < y i) (hyk : y k = 0)
    (hu : ∀ i < m, 0 ≤ u i ∧ ∀ ω ∈ Icc lo hi, x i * deriv (c.f ω) (x i) ≤ u i) (hv : ∀ i < k, 0 ≤ v i ∧ ∀ ω ∈ Icc lo hi, -(y i * deriv (c.f ω) (y i)) ≤ v i)
    (hend : ∀ ω ∈ Icc lo hi, deriv (c.f ω) (x m) ≤ 0) {B : ℝ} (hB : ∀ ω ∈ Icc lo hi, ∀ K ∈ 𝒦, c.gradF φ' ζ' ω0 (ω - ω0) + quadForm K (ω - ω0) / 2 ≤ B) :
    ∀ ω ∈ Icc lo hi, ∀ t, 0 < t → c.f ω t ≤ c.F ω0 + B +
      max (∑ i ∈ Finset.range m, u i * ((x (i + 1) - x i) / x i)) (∑ i ∈ Finset.range k, v i * ((y i - y (i + 1)) / y i)) := by
  intro ω h t ht
  have h1 := steps_gain (hconc ω h) (g' := deriv (c.f ω)) (fun x hx => by rw [c.deriv_scale ω hx]; exact c.hasDeriv_scale ω hx) hx0 hx hy0 hy hyk (fun i hi => ⟨(hu i hi).1, (hu i hi).2 ω h⟩)
    (fun i hi => ⟨(hv i hi).1, (hv i hi).2 ω h⟩) (hend ω h) ht
  have h2 := CellSum.at_one hφ hζ h0 hK h (hB ω h)
  unfold CellSum.F at h2 ⊢
  linarith

/-- The maximum of the page: with `𝒦` an interval for each entry, one of the numbers of (a), over `ω` in `Ω` and `K` in `𝒦`, is the greatest, and `C` can be it. With `a = 0` the last term
is gone, and it is the maximum of (b) and (c). -/
theorem cell_top_exists (h : lo ≤ hi) {K₁ K₂ : ℝ × ℝ × ℝ} (hK : K₁ ≤ K₂) (D : ℝ × ℝ →L[ℝ] ℝ) (ω0 : ℝ × ℝ) (S₀ κ₁ κ₂ a : ℝ) :
    ∃ C, IsGreatest {z | ∃ ω ∈ Icc lo hi, ∃ K ∈ Icc K₁ K₂, z = D (ω - ω0) + quadForm K (ω - ω0) / 2 + a * (|S₀| + κ₁ * |(ω - ω0).1| + κ₂ * |(ω - ω0).2|) ^ 2} C := by
  have hc : IsCompact (Icc lo hi ×ˢ Icc K₁ K₂) := isCompact_Icc.prod isCompact_Icc
  have hn : (Icc lo hi ×ˢ Icc K₁ K₂).Nonempty := ⟨(lo, K₁), left_mem_Icc.mpr h, left_mem_Icc.mpr hK⟩
  have hf : Continuous fun z : (ℝ × ℝ) × ℝ × ℝ × ℝ => D (z.1 - ω0) + quadForm z.2 (z.1 - ω0) / 2 + a * (|S₀| + κ₁ * |(z.1 - ω0).1| + κ₂ * |(z.1 - ω0).2|) ^ 2 := by
    unfold quadForm; fun_prop
  obtain ⟨⟨ω₁, K⟩, ⟨h1, h2⟩, hmax⟩ := hc.exists_isMaxOn hn hf.continuousOn
  have hall := isMaxOn_iff.mp hmax
  refine ⟨D (ω₁ - ω0) + quadForm K (ω₁ - ω0) / 2 + a * (|S₀| + κ₁ * |(ω₁ - ω0).1| + κ₂ * |(ω₁ - ω0).2|) ^ 2, ⟨ω₁, h1, K, h2, rfl⟩, ?_⟩
  rintro y ⟨ω, hω, K', hK', rfl⟩
  exact hall (ω, K') (Set.mk_mem_prod hω hK')

end Ceiling

/-- The conditions of `cell_ceiling` can hold, and its ceiling be reached: `f = log x - x` on the square from `(0, 0)` to `(1, 1)`, with `ρ = 1/2`, `μ = 4/9` and the ceiling `F(ω0) + 0 = -1`. -/
theorem cell_can_hold : ∃ (c : CellSum (Fin 1)) (φ' : ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ) (ζ' : Fin 1 → ℝ × ℝ → ℝ × ℝ →L[ℝ] ℝ), (∀ ω x, c.f ω x = log x - x) ∧
    (∀ ω ∈ Icc ((0:ℝ), (0:ℝ)) (1, 1), ConcaveOn ℝ (Ioi 0) (c.f ω)) ∧ GradOn (Icc (0, 0) (1, 1)) c.φ φ' ∧ (∀ j, GradOn (Icc (0, 0) (1, 1)) (c.ζ j) (ζ' j)) ∧
    c.BendsWithin (Icc (0, 0) (1, 1)) (0, 0) {(0, 0, 0)} ∧ (∀ ω ∈ Icc ((0:ℝ), (0:ℝ)) (1, 1), |c.gradS ζ' ω (1, 0)| ≤ 0 ∧ |c.gradS ζ' ω (0, 1)| ≤ 0) ∧
    (∀ ω ∈ Icc ((0:ℝ), (0:ℝ)) (1, 1), ∀ x, 0 < x → |x - 1| ≤ 1 / 2 → 4 / 9 ≤ -deriv (deriv (c.f ω)) x) ∧ (∀ ω ∈ Icc ((0:ℝ), (0:ℝ)) (1, 1), |c.S ω| ≤ 1 / 2 * (4 / 9)) ∧
    ∀ ω ∈ Icc ((0:ℝ), (0:ℝ)) (1, 1), ∀ K ∈ ({(0, 0, 0)} : Set (ℝ × ℝ × ℝ)),
      c.gradF φ' ζ' (0, 0) (ω - (0, 0)) + quadForm K (ω - (0, 0)) / 2 + (|c.S (0, 0)| + 0 * |(ω - (0, 0)).1| + 0 * |(ω - (0, 0)).2|) ^ 2 / (2 * (4 / 9)) ≤ 0 := by
  let c : CellSum (Fin 1) := ⟨1, fun _ => 0, fun _ => .alive, fun _ => 1, fun _ _ => 0⟩
  have hf : ∀ ω x, c.f ω x = log x - x := fun ω x => by simp [c, CellSum.f, ScaleKind.val]; ring
  have hS : ∀ ω, c.S ω = 0 := fun ω => by simp [c, CellSum.S, ScaleKind.slope]
  have hF : ∀ ω, c.F ω = -1 := fun ω => by rw [CellSum.F, hf]; simp
  have h0 : ∀ C : ℝ, GradOn (Icc ((0:ℝ), (0:ℝ)) (1, 1)) (fun _ => C) fun _ => 0 := fun C => ⟨continuousOn_const, fun ω _ => hasFDerivWithinAt_const _ _ _⟩
  refine ⟨c, fun _ => 0, fun _ _ => 0, hf, fun ω _ => ?_, h0 0, fun _ => h0 0, fun ω _ => ⟨∅, fun t _ _ => ⟨0, ?_, _, rfl, by simp [quadForm]⟩⟩, fun ω _ => by simp [CellSum.gradS], fun ω _ x hx h => ?_, fun ω _ => ?_, ?_⟩
  · rw [show c.f ω = fun x => log x - x from funext (hf ω)]
    exact strictConcaveOn_log_Ioi.concaveOn.sub (convexOn_id (convex_Ioi 0))
  · simp only [hF, deriv_const']; exact hasDerivAt_const _ _
  · rw [c.deriv_scale2 ω hx]
    have h1 := abs_le.mp h
    have e : -((∑ j, c.n j * (c.kind j).bend (x * exp (c.ζ j ω)) - (c.N + ∑ j, c.n j * (c.kind j).slope (x * exp (c.ζ j ω)))) / x ^ 2) = 1 / x ^ 2 := by
      simp [c, ScaleKind.bend, ScaleKind.slope]; ring
    rw [e, le_div_iff₀ (by positivity)]
    nlinarith
  · rw [hS]; norm_num
  · rintro ω - K rfl
    rw [hS]; simp [CellSum.gradF, quadForm]

end Surpyval.OffsetWindow
