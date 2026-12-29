import SurpyvalProofs.WeibullRegressionsTerms
import SurpyvalProofs.WeibullRegressionsLook

/-!
# The Weibull regression without a search: the sum over the units

`Units.bowl` is `F` of `docs/proofs/weibull_direct_regressions.rst`, a sum over units of what `WeibullRegressionsTerms.lean` says one adds,
with its slope and the matrix of its second slopes. Here it is shown to be convex, strictly if the rows determine the unknowns, to go to
infinity as the shape goes to 0, and its second slopes to fall no faster than the page says (step (1) of Theorem 3).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.WeibullRegressions

variable {m ι : Type*} [Fintype m] [DecidableEq m] [Fintype ι]

/-- The units: how many or their weight, the row `r` with `r'θ` the log of the cumulative hazard at the (first) age, and what is known. -/
structure Units (m ι : Type*) where
  n : ι → ℝ
  r : ι → m → ℝ
  k : ι → Kind
  v : m → ℝ

structure Units.Legal (U : Units m ι) : Prop where
  n_pos : ∀ i, 0 < U.n i
  legal : ∀ i, (U.k i).Legal

/-- What a unit adds, at `θ`, from one of the functions of `Kind`. -/
noncomputable def Units.at (U : Units m ι) (f : Kind → ℝ → ℝ → ℝ) (θ : m → ℝ) (i : ι) : ℝ := U.n i * f (U.k i) (U.r i ⬝ᵥ θ) (U.v ⬝ᵥ θ)

/-- `F`, `G` and `H` of the page. -/
noncomputable def Units.bowl (U : Units m ι) : Bowl m where
  v := U.v
  G θ := ∑ i, U.at Kind.val θ i
  grad θ := ∑ i, (U.at Kind.fx θ i • U.r i + U.at Kind.fb θ i • U.v)
  hess θ := ∑ i, (U.at Kind.fxx θ i • vecMulVec (U.r i) (U.r i) + U.at Kind.fxb θ i • (vecMulVec (U.r i) U.v + vecMulVec U.v (U.r i)) +
    U.at Kind.fbb θ i • vecMulVec U.v U.v)

/-- The weights of `(r'h)²` and of `h_b²` that `H̄` keeps. -/
noncomputable def Kind.lxx : Kind → ℝ → ℝ → ℝ
  | .none, _, _ => 0
  | .exact, x, _ => exp x
  | .running, x, _ => exp x
  | .failedBy, x, _ => qBend x
  | .gap _, x, _ => exp x

noncomputable def Kind.lbb : Kind → ℝ → ℝ → ℝ
  | .exact, _, b => (b ^ 2)⁻¹
  | .gap τ, x, b => eps (gapLog τ x b) * ownBend τ b
  | _, _, _ => 0

/-- `H̄` of the page: `H` without `n q''(w) w'²` of the units that failed between two ages. -/
noncomputable def Units.least (U : Units m ι) (θ : m → ℝ) : Matrix m m ℝ :=
  ∑ i, (U.at Kind.lxx θ i • vecMulVec (U.r i) (U.r i) + U.at Kind.lbb θ i • vecMulVec U.v U.v)

/-- No direction leaves alone all that the units speak of. -/
def Units.Determined (U : Units m ι) : Prop :=
  ∀ h : m → ℝ, (∀ i, (U.k i ≠ .none → U.r i ⬝ᵥ h = 0) ∧ ((U.k i).HoldsShape → U.v ⬝ᵥ h = 0)) → h = 0

variable {U : Units m ι} {θ h : m → ℝ}

omit [DecidableEq m] in
lemma quad_vec (r s h : m → ℝ) : h ⬝ᵥ (vecMulVec r s *ᵥ h) = (r ⬝ᵥ h) * (s ⬝ᵥ h) := by
  rw [vecMulVec_mulVec, dotProduct_smul, dotProduct_comm h r]; simp

omit [DecidableEq m] in
lemma Units.quad (U : Units m ι) (θ h : m → ℝ) : h ⬝ᵥ (U.bowl.hess θ *ᵥ h) =
    ∑ i, U.n i * ((U.k i).low (U.r i ⬝ᵥ θ) (U.v ⬝ᵥ θ) (U.r i ⬝ᵥ h) (U.v ⬝ᵥ h) + (U.k i).rest (U.r i ⬝ᵥ θ) (U.v ⬝ᵥ θ) (U.r i ⬝ᵥ h) (U.v ⬝ᵥ h)) := by
  simp only [Units.bowl, sum_mulVec, add_mulVec, smul_mulVec, dotProduct_sum, dotProduct_add, dotProduct_smul, quad_vec, smul_eq_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Kind.second, Units.at, Units.at, Units.at]; ring

omit [DecidableEq m] in
lemma Units.quad_least (U : Units m ι) (θ h : m → ℝ) :
    h ⬝ᵥ (U.least θ *ᵥ h) = ∑ i, U.n i * (U.k i).low (U.r i ⬝ᵥ θ) (U.v ⬝ᵥ θ) (U.r i ⬝ᵥ h) (U.v ⬝ᵥ h) := by
  simp only [Units.least, sum_mulVec, add_mulVec, smul_mulVec, dotProduct_sum, dotProduct_add, dotProduct_smul, quad_vec, smul_eq_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Units.at, Units.at]
  cases U.k i <;> simp only [Kind.lxx, Kind.lbb, Kind.low] <;> ring

omit [DecidableEq m] in
lemma Units.quad_ge (hU : U.Legal) (hθ : 0 < U.v ⬝ᵥ θ) (h : m → ℝ) : 0 ≤ h ⬝ᵥ (U.least θ *ᵥ h) ∧ h ⬝ᵥ (U.least θ *ᵥ h) ≤ h ⬝ᵥ (U.bowl.hess θ *ᵥ h) := by
  rw [U.quad, U.quad_least]
  exact ⟨Finset.sum_nonneg fun i _ => mul_nonneg (hU.n_pos i).le (Kind.low_nonneg (hU.legal i) hθ _ _ _),
    Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (by linarith [(U.k i).rest_nonneg (U.r i ⬝ᵥ θ) (U.v ⬝ᵥ θ) (U.r i ⬝ᵥ h) (U.v ⬝ᵥ h)]) (hU.n_pos i).le⟩

omit [DecidableEq m] in
/-- `H̄`, and so `H`, is above 0 in every direction if the rows determine the unknowns. -/
lemma Units.least_pos (hU : U.Legal) (hd : U.Determined) (hθ : 0 < U.v ⬝ᵥ θ) (hh : h ≠ 0) : 0 < h ⬝ᵥ (U.least θ *ᵥ h) := by
  refine lt_of_le_of_ne (U.quad_ge hU hθ h).1 fun e => hh (hd h fun i => ?_)
  rw [U.quad_least] at e
  have a := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => mul_nonneg (hU.n_pos i).le (Kind.low_nonneg (hU.legal i) hθ _ _ _)).1 e.symm i (Finset.mem_univ i)
  exact Kind.still (hU.legal i) hθ ((mul_eq_zero.1 a).resolve_left (hU.n_pos i).ne')

omit [DecidableEq m] in
lemma Units.determined_of_least (hH : (U.least θ).PosDef) : U.Determined := fun h hh => by
  by_contra h0
  have pos : 0 < h ⬝ᵥ (U.least θ *ᵥ h) := by simpa using hH.dotProduct_mulVec_pos h0
  rw [U.quad_least] at pos
  refine pos.ne' (Finset.sum_eq_zero fun i _ => ?_)
  obtain ⟨h1, h2⟩ := hh i
  cases hk : U.k i with
  | none => simp [Kind.low]
  | exact => rw [h1 (by rw [hk]; simp), h2 (by rw [hk]; trivial)]; simp [Kind.low]
  | running => rw [h1 (by rw [hk]; simp)]; simp [Kind.low]
  | failedBy => rw [h1 (by rw [hk]; simp)]; simp [Kind.low]
  | gap τ => rw [h1 (by rw [hk]; simp), h2 (by rw [hk]; trivial)]; simp [Kind.low]

/-- `θ ↦ r'θ` with its slope. -/
noncomputable def dotL (r : m → ℝ) : (m → ℝ) →L[ℝ] ℝ := LinearMap.toContinuousLinearMap (dotProductBilin ℝ ℝ r)

omit [DecidableEq m] in
lemma dotL_apply (r h : m → ℝ) : dotL r h = r ⬝ᵥ h := rfl

omit [DecidableEq m] in
lemma hasF_dot (r θ : m → ℝ) : HasFDerivAt (fun θ : m → ℝ => r ⬝ᵥ θ) (dotL r) θ := (dotL r).hasFDerivAt

omit [DecidableEq m] in
lemma Units.dG (hU : U.Legal) (hθ : θ ∈ U.bowl.Dom) :
    HasFDerivAt U.bowl.G (LinearMap.toContinuousLinearMap (dotProductBilin ℝ ℝ (U.bowl.grad θ))) θ := by
  have hb : 0 < U.v ⬝ᵥ θ := hθ
  refine (HasFDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => (Kind.hasF_val (hU.legal i) (hasF_dot (U.r i) θ) (hasF_dot U.v θ) hb).const_mul (U.n i)).congr_fderiv ?_
  ext h
  have e : (LinearMap.toContinuousLinearMap (dotProductBilin ℝ ℝ (U.bowl.grad θ))) h = U.bowl.grad θ ⬝ᵥ h := rfl
  rw [e]
  simp only [_root_.sum_apply, _root_.smul_apply, _root_.add_apply, dotL_apply, smul_eq_mul, Units.bowl, Units.at,
    sum_dotProduct, add_dotProduct, smul_dotProduct]
  exact Finset.sum_congr rfl fun i _ => by ring

omit [DecidableEq m] in
lemma Units.dg (hU : U.Legal) (hθ : θ ∈ U.bowl.Dom) :
    HasFDerivAt U.bowl.grad (LinearMap.toContinuousLinearMap (U.bowl.hess θ).mulVecLin) θ := by
  have hb : 0 < U.v ⬝ᵥ θ := hθ
  refine (HasFDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) =>
    (((Kind.hasF_fx (hU.legal i) (hasF_dot (U.r i) θ) (hasF_dot U.v θ) hb).const_mul (U.n i)).smul_const (U.r i)).add
      (((Kind.hasF_fb (hU.legal i) (hasF_dot (U.r i) θ) (hasF_dot U.v θ) hb).const_mul (U.n i)).smul_const U.v)).congr_fderiv ?_
  refine ContinuousLinearMap.ext fun h => ?_
  have e : (LinearMap.toContinuousLinearMap (U.bowl.hess θ).mulVecLin) h = U.bowl.hess θ *ᵥ h := rfl
  rw [e]
  simp only [_root_.sum_apply, _root_.add_apply, ContinuousLinearMap.smulRight_apply, _root_.smul_apply, dotL_apply, smul_eq_mul,
    Units.bowl, Units.at, sum_mulVec, add_mulVec, smul_mulVec, vecMulVec_mulVec]
  refine Finset.sum_congr rfl fun i _ => ?_
  funext j
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
  ring

omit [DecidableEq m] in
lemma Units.smooth (hU : U.Legal) (hθ : θ ∈ U.bowl.Dom) : ContDiffAt ℝ 1 (fun θ => (fun i j => U.bowl.hess θ i j : m → m → ℝ)) θ := by
  have hb : 0 < U.v ⬝ᵥ θ := hθ
  refine contDiffAt_pi.2 fun a => contDiffAt_pi.2 fun b => ?_
  have e : (fun θ => U.bowl.hess θ a b) = fun θ => ∑ i, (U.at Kind.fxx θ i * (U.r i a * U.r i b) + U.at Kind.fxb θ i * (U.r i a * U.v b + U.v a * U.r i b) +
      U.at Kind.fbb θ i * (U.v a * U.v b)) := by
    funext θ; simp only [Units.bowl, Matrix.sum_apply, Matrix.add_apply, Matrix.smul_apply, vecMulVec_apply, smul_eq_mul]
  rw [e]
  refine ContDiffAt.sum fun i _ => ?_
  obtain ⟨h1, h2, h3⟩ := Kind.smooth (hU.legal i) (dotL (U.r i)).contDiff.contDiffAt (dotL U.v).contDiff.contDiffAt (e := θ) hb
  exact (((contDiffAt_const.mul h1).mul contDiffAt_const).add ((contDiffAt_const.mul h2).mul contDiffAt_const)).add ((contDiffAt_const.mul h3).mul contDiffAt_const)

omit [DecidableEq m] in
lemma isHermitian_hess (U : Units m ι) (θ : m → ℝ) : (U.bowl.hess θ).IsHermitian := by
  ext a b
  simp only [Units.bowl, conjTranspose_apply, star_trivial, Matrix.sum_apply, Matrix.add_apply, Matrix.smul_apply, vecMulVec_apply, smul_eq_mul]
  exact Finset.sum_congr rfl fun i _ => by ring

omit [DecidableEq m] in
lemma isHermitian_least (U : Units m ι) (θ : m → ℝ) : (U.least θ).IsHermitian := by
  ext a b
  simp only [Units.least, conjTranspose_apply, star_trivial, Matrix.sum_apply, Matrix.add_apply, Matrix.smul_apply, vecMulVec_apply, smul_eq_mul]
  exact Finset.sum_congr rfl fun i _ => by ring

omit [DecidableEq m] in
lemma Units.least_posDef (hU : U.Legal) (hd : U.Determined) (hθ : 0 < U.v ⬝ᵥ θ) : (U.least θ).PosDef :=
  Matrix.PosDef.of_dotProduct_mulVec_pos (isHermitian_least U θ) fun x hx => by rw [star_trivial]; exact U.least_pos hU hd hθ hx

omit [DecidableEq m] in
/-- With rows that determine the unknowns `F` has all that Newton's steps need. -/
theorem Units.good (hU : U.Legal) (hd : U.Determined) : U.bowl.Good where
  dG _ hθ := U.dG hU hθ
  dg _ hθ := U.dg hU hθ
  smooth _ hθ := U.smooth hU hθ
  pos θ hθ := Matrix.PosDef.of_dotProduct_mulVec_pos (isHermitian_hess U θ) fun x hx => by
    rw [star_trivial]; exact (U.least_pos hU hd hθ hx).trans_le (U.quad_ge hU hθ x).2

/-! ## Convex, whatever the rows -/

omit [DecidableEq m] in
/-- `F` is convex on `b > 0`. -/
theorem Units.convexOn (hU : U.Legal) : ConvexOn ℝ U.bowl.Dom U.bowl.G := by
  refine ⟨U.bowl.convex_dom, fun x hx y hy a b ha hb hab => ?_⟩
  obtain rfl : a = 1 - b := by linarith
  have mem : ∀ t ∈ Icc (0 : ℝ) 1, x + t • (y - x) ∈ U.bowl.Dom := fun t ht => Bowl.line_mem hx hy ht.1 ht.2
  have d1 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => U.bowl.G (x + t • (y - x))) (U.bowl.grad (x + t • (y - x)) ⬝ᵥ (y - x)) t := fun t ht =>
    HasFDerivAt.comp_hasDerivAt (l := U.bowl.G) t (U.dG hU (mem t ht)) (Bowl.hasDeriv_line x (y - x) t)
  have d2 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => U.bowl.grad (x + t • (y - x)) ⬝ᵥ (y - x)) ((y - x) ⬝ᵥ (U.bowl.hess (x + t • (y - x)) *ᵥ (y - x))) t := fun t ht => by
    have a : HasDerivAt (fun t : ℝ => U.bowl.grad (x + t • (y - x))) (U.bowl.hess (x + t • (y - x)) *ᵥ (y - x)) t :=
      HasFDerivAt.comp_hasDerivAt (l := U.bowl.grad) t (U.dg hU (mem t ht)) (Bowl.hasDeriv_line x (y - x) t)
    refine (HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => ((hasDerivAt_pi.1 a) i).mul_const ((y - x) i)).congr_deriv ?_
    rw [dotProduct_comm]; rfl
  have c := convexOn_of_hasDerivWithinAt2_nonneg (convex_Icc (0 : ℝ) 1) (fun t ht => (d1 t ht).continuousAt.continuousWithinAt)
    (fun t ht => (d1 t (interior_subset ht)).hasDerivWithinAt) (fun t ht => (d2 t (interior_subset ht)).hasDerivWithinAt)
    fun t ht => (U.quad_ge hU (mem t (interior_subset ht)) (y - x)).1.trans (U.quad_ge hU (mem t (interior_subset ht)) (y - x)).2
  have k := c.2 (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) ha hb hab
  simp only [smul_eq_mul, mul_zero, mul_one, zero_add, zero_smul, add_zero, one_smul, add_sub_cancel] at k
  have e : (1 - b) • x + b • y = x + b • (y - x) := by module
  rw [e]; exact k

/-! ## The edge -/

lemma q_nonneg (v : ℝ) : 0 ≤ q v := neg_nonneg.2 (log_nonpos (seen_pos v).le (by linarith [exp_pos (-exp v)]))

lemma q_ge (v : ℝ) : -v ≤ q v := by
  have a : 1 - exp (-exp v) ≤ exp v := by linarith [add_one_le_exp (-exp v)]
  have := log_le_log (seen_pos v) a
  rw [log_exp] at this; unfold q; linarith

lemma Kind.val_nonneg (k : Kind) {x b : ℝ} (h0 : 0 < b) (h1 : b ≤ 1) : 0 ≤ k.val x b := by
  cases k with
  | none => exact le_rfl
  | exact => have := log_nonpos h0.le h1; have := add_one_le_exp x; simp only [Kind.val]; linarith
  | running => exact (exp_pos x).le
  | failedBy => exact q_nonneg x
  | gap τ => exact add_nonneg (exp_pos x).le (q_nonneg _)

/-- As the shape goes to 0 what one unit adds that failed at a known age or between two goes to infinity. -/
lemma Kind.edge {k : Kind} (hk : k.Legal) (hs : k.HoldsShape) (A c : ℝ) : ∀ᶠ b in 𝓝[>] (0 : ℝ), ∀ x ≤ A, c < k.val x b := by
  cases k with
  | none => exact hs.elim
  | running => exact hs.elim
  | failedBy => exact hs.elim
  | exact =>
    filter_upwards [tendsto_log_nhdsGT_zero.eventually (eventually_lt_atBot (-c))] with b hb x _
    have := add_one_le_exp x
    simp only [Kind.val]; linarith
  | gap τ =>
    have hτ : 0 < τ := hk
    have t : Tendsto (fun b : ℝ => exp (τ * b) - 1) (𝓝[>] 0) (𝓝[>] 0) := by
      refine tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩
      · have : ContinuousAt (fun b : ℝ => exp (τ * b) - 1) 0 := by fun_prop
        have := this.tendsto
        simp only [mul_zero, exp_zero, sub_self] at this
        exact this.mono_left nhdsWithin_le_nhds
      · filter_upwards [self_mem_nhdsWithin] with b hb using gapGrown_pos hτ hb
    filter_upwards [(tendsto_log_nhdsGT_zero.comp t).eventually (eventually_lt_atBot (-c - A))] with b hb x hx
    have a := q_ge (gapLog τ x b)
    have := exp_pos x
    simp only [Function.comp_apply] at hb
    simp only [Kind.val, gapLog] at a ⊢; linarith

omit [DecidableEq m] in
/-- If some unit failed at a known age or between two, `F` goes to infinity as the shape goes to 0 with the other unknowns bounded. -/
theorem Units.edge (hU : U.Legal) (hs : ∃ i, (U.k i).HoldsShape) : U.bowl.Edge := by
  intro θ h0 c
  obtain ⟨i, hi⟩ := hs
  have cb : Tendsto (fun x : m → ℝ => U.v ⬝ᵥ x) (𝓝 θ) (𝓝 0) := by have := (Bowl.continuous_dot U.v).tendsto θ; rwa [show U.v ⬝ᵥ θ = 0 from h0] at this
  have k := Kind.edge (hU.legal i) hi (U.r i ⬝ᵥ θ + 1) (c / U.n i)
  rw [eventually_nhdsWithin_iff] at k
  filter_upwards [cb.eventually k, cb.eventually (gt_mem_nhds one_pos), (Bowl.continuous_dot (U.r i)).continuousAt.eventually (gt_mem_nhds (lt_add_one _))] with x h1 h2 h3 hx
  have hb : 0 < U.v ⬝ᵥ x := hx
  have a := h1 hb _ h3.le
  rw [div_lt_iff₀ (hU.n_pos i)] at a
  have b := Finset.single_le_sum (f := fun i => U.at Kind.val x i) (fun i _ => mul_nonneg (hU.n_pos i).le (Kind.val_nonneg _ hb h2.le)) (Finset.mem_univ i)
  simp only [Units.at] at b
  show c < ∑ i, U.n i * (U.k i).val (U.r i ⬝ᵥ x) (U.v ⬝ᵥ x)
  linarith

/-! ## Step (1) of Theorem 3 -/

/-- `σ` of the page: how far the shape can go, as a share of itself, in a move of the length 1. -/
noncomputable def Units.sigma (U : Units m ι) (θ : m → ℝ) : ℝ := reach (U.least θ) U.v / (U.v ⬝ᵥ θ)

/-- `Λ` is at least what the page lists for the unit. -/
def Units.Listed (U : Units m ι) (θ : m → ℝ) (Λ : ℝ) (i : ι) : Prop :=
  match U.k i with
  | .none => True
  | .exact => reach (U.least θ) (U.r i) ≤ Λ
  | .running => reach (U.least θ) (U.r i) ≤ Λ
  | .failedBy => max 1 (1.72 * exp (U.r i ⬝ᵥ θ)) * reach (U.least θ) (U.r i) ≤ Λ
  | .gap τ => reach (U.least θ) (U.r i) ≤ Λ ∧
      (2 + τ * (U.v ⬝ᵥ θ)) * U.sigma θ + 1.72 * exp (gapLog τ (U.r i ⬝ᵥ θ) (U.v ⬝ᵥ θ)) * reach (U.least θ) (U.r i + pull τ (U.v ⬝ᵥ θ) • U.v) ≤ Λ

/-- `t ≤ 1 / κ` for the `κ` that make up `T` of the page. -/
def Units.Within (U : Units m ι) (θ : m → ℝ) (t : ℝ) (i : ι) : Prop :=
  match U.k i with
  | .failedBy => t * reach (U.least θ) (U.r i) ≤ 1
  | .gap τ => t * reach (U.least θ) (U.r i + pull τ (U.v ⬝ᵥ θ) • U.v) ≤ 1
  | _ => True

/-- `w` is below its tangent. -/
lemma gapLog_le {τ x b x' b' : ℝ} (hτ : 0 < τ) (hb : 0 < b) (hb' : 0 < b + b') : gapLog τ (x + x') (b + b') ≤ gapLog τ x b + (x' + pull τ b * b') := by
  have A0 := gapShare_pos hτ hb
  have g0 := gapGrown_pos hτ hb
  have g1 := gapGrown_pos hτ hb'
  set A := 1 - exp (-(τ * b)) with hA
  have A1 : A ≤ 1 := by linarith [exp_pos (-(τ * b))]
  -- `e^s ≤ A e^(s/A) + 1 - A`
  have c := convexOn_exp.2 (mem_univ (τ * b' / A)) (mem_univ (0 : ℝ)) A0.le (sub_nonneg.2 A1) (by ring)
  simp only [smul_eq_mul, mul_zero, add_zero, exp_zero, mul_one] at c
  rw [show A * (τ * b' / A) = τ * b' by field_simp] at c
  have e : exp (τ * b) * exp (-(τ * b)) = 1 := by rw [← exp_add]; simp
  have e2 : exp (τ * (b + b')) = exp (τ * b) * exp (τ * b') := by rw [← exp_add]; ring_nf
  have k : exp (τ * (b + b')) - 1 ≤ (exp (τ * b) - 1) * exp (τ * b' / A) := by
    rw [e2]
    have h1 : exp (τ * b) * A = exp (τ * b) - 1 := by rw [hA]; linear_combination -e
    have := mul_le_mul_of_nonneg_left c (exp_pos (τ * b)).le
    calc _ ≤ exp (τ * b) * (A * exp (τ * b' / A) + (1 - A)) - 1 := by linarith
      _ = (exp (τ * b) * A) * exp (τ * b' / A) + (exp (τ * b) - exp (τ * b) * A) - 1 := by ring
      _ = _ := by rw [h1]; ring
  have l := log_le_log g1 k
  rw [log_mul g0.ne' (exp_pos _).ne', log_exp] at l
  have p : pull τ b * b' = τ * b' / A := by rw [pull]; ring
  rw [gapLog, gapLog, p]; linarith

/-- **Theorem 3**, step (1): no part of `H̄` falls faster than `e^(-Λ t)`. -/
theorem Units.slow (hU : U.Legal) (hH : (U.least θ).PosDef) (hθ : 0 < U.v ⬝ᵥ θ) {Λ T : ℝ} (hσ : 2 * U.sigma θ ≤ Λ) (hΛ : ∀ i, U.Listed θ Λ i)
    (hT : Λ * T < 2) (hW : ∀ i, U.Within θ T i) : U.bowl.Slow θ (U.least θ) Λ T := by
  intro h h1 t t0 tT
  have l1 : len (U.least θ) h = 1 := by rw [len, h1, sqrt_one]
  have R : ∀ r : m → ℝ, |r ⬝ᵥ h| ≤ reach (U.least θ) r := fun r => by have := dot_le_reach hH r h; rwa [l1, mul_one] at this
  set b := U.v ⬝ᵥ θ with hb
  set s := t * (U.v ⬝ᵥ h) / b with hs
  have σ0 : 0 ≤ U.sigma θ := div_nonneg (reach_nonneg _ _) hθ.le
  have Λ0 : 0 ≤ Λ := by linarith
  have as : |s| ≤ U.sigma θ * t := by
    rw [hs, abs_div, abs_mul, abs_of_nonneg t0, abs_of_pos hθ, Units.sigma, div_mul_eq_mul_div]
    exact div_le_div_of_nonneg_right (by rw [mul_comm]; exact mul_le_mul_of_nonneg_right (R _) t0) hθ.le
  have s1 : -1 < s := by
    have a : |s| < 1 := by
      have : 2 * U.sigma θ * t ≤ Λ * T := mul_le_mul hσ tT t0 Λ0
      linarith
    linarith [neg_abs_le s]
  have eb : U.v ⬝ᵥ (θ + t • h) = b * (1 + s) := by rw [Bowl.dot_line, ← hb, hs]; field_simp
  have b1 : 0 < b * (1 + s) := mul_pos hθ (by linarith)
  have mem : θ + t • h ∈ U.bowl.Dom := by show 0 < U.v ⬝ᵥ (θ + t • h); rw [eb]; exact b1
  refine ⟨mem, ?_⟩
  refine le_trans ?_ (U.quad_ge hU mem h).2
  have e1 : exp (-(Λ * t)) = exp (-(Λ * t)) * (h ⬝ᵥ (U.least θ *ᵥ h)) := by rw [h1, mul_one]
  rw [e1, U.quad_least, U.quad_least, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [mul_left_comm]
  refine mul_le_mul_of_nonneg_left ?_ (hU.n_pos i).le
  rw [Bowl.dot_line (U.r i), eb, ← hb]
  set x := U.r i ⬝ᵥ θ
  set x' := U.r i ⬝ᵥ h with hx'
  -- a weight `e^x`
  have wexp : reach (U.least θ) (U.r i) ≤ Λ → exp (-(Λ * t)) * exp x ≤ exp (x + t * x') := fun hr => by
    rw [← exp_add]; refine exp_le_exp.2 ?_
    have a : |t * x'| ≤ Λ * t := by rw [abs_mul, abs_of_nonneg t0, mul_comm]; exact mul_le_mul_of_nonneg_right ((R _).trans hr) t0
    linarith [neg_abs_le (t * x')]
  have less : ∀ {a c : ℝ}, a ≤ c → exp (-c) ≤ exp (-a) := fun h => exp_le_exp.2 (neg_le_neg h)
  have key := hΛ i
  have wit := hW i
  have hlg := hU.legal i
  unfold Units.Listed at key
  unfold Units.Within at wit
  cases hk : U.k i with
  | none => simp [Kind.low]
  | running =>
    rw [hk] at key
    simp only [Kind.low]
    calc _ = exp (-(Λ * t)) * exp x * x' ^ 2 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right (wexp key) (sq_nonneg _)
  | exact =>
    rw [hk] at key
    simp only [Kind.low]
    have a := LS.End.bend_slow (e := .spread) trivial hθ s1 le_rfl le_rfl
    simp only [LS.End.bend, inv_pow, add_zero] at a
    have c := (mul_le_mul_of_nonneg_right (less (show 2 * |s| ≤ Λ * t by nlinarith)) (inv_nonneg.2 (sq_nonneg b))).trans a
    calc _ = exp (-(Λ * t)) * exp x * x' ^ 2 + exp (-(Λ * t)) * (b ^ 2)⁻¹ * (U.v ⬝ᵥ h) ^ 2 := by ring
      _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_right (wexp key) (sq_nonneg _)) (mul_le_mul_of_nonneg_right c (sq_nonneg _))
  | failedBy =>
    rw [hk] at key wit
    simp only at key wit
    simp only [Kind.low]
    have r0 := reach_nonneg (U.least θ) (U.r i)
    have ax : |t * x'| ≤ t * reach (U.least θ) (U.r i) := by rw [abs_mul, abs_of_nonneg t0]; exact mul_le_mul_of_nonneg_left (R _) t0
    have main : exp (-(Λ * t)) * qBend x ≤ qBend (x + t * x') := by
      rcases le_total (t * x') 0 with hd | hd
      · refine (mul_le_mul_of_nonneg_right (exp_le_exp.2 ?_) (qBend_pos x).le).trans ((qBend_slow x (t * x')).1 hd)
        have a : reach (U.least θ) (U.r i) ≤ Λ := (le_mul_of_one_le_left r0 (le_max_left _ _)).trans key
        have := mul_le_mul_of_nonneg_left a t0
        linarith [neg_abs_le (t * x')]
      · refine (mul_le_mul_of_nonneg_right (less ?_) (qBend_pos x).le).trans ((qBend_slow x (t * x')).2 hd)
        have d1 : t * x' ≤ 1 := (le_abs_self _).trans (ax.trans ((mul_le_mul_of_nonneg_right tT r0).trans wit))
        have a : 1.72 * exp x * reach (U.least θ) (U.r i) ≤ Λ := (mul_le_mul_of_nonneg_right (le_max_right _ _) r0).trans key
        calc exp x * (exp (t * x') - 1) ≤ exp x * (1.72 * (t * x')) := mul_le_mul_of_nonneg_left (chord hd d1) (exp_pos x).le
          _ ≤ exp x * (1.72 * (t * reach (U.least θ) (U.r i))) := by have := (le_abs_self _).trans ax; have := exp_pos x; gcongr
          _ = 1.72 * exp x * reach (U.least θ) (U.r i) * t := by ring
          _ ≤ _ := mul_le_mul_of_nonneg_right a t0
    calc _ = exp (-(Λ * t)) * qBend x * x' ^ 2 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right main (sq_nonneg _)
  | gap τ =>
    rw [hk] at key wit hlg
    simp only at key wit
    have hτ : 0 < τ := hlg
    simp only [Kind.low]
    set rw := U.r i + pull τ b • U.v with hrw
    have r0 := reach_nonneg (U.least θ) rw
    set w := gapLog τ x b
    set w' := gapLog τ (x + t * x') (b * (1 + s))
    have ew : rw ⬝ᵥ h = x' + pull τ b * (U.v ⬝ᵥ h) := by rw [hrw, add_dotProduct, smul_dotProduct, smul_eq_mul]
    have ebs : b * (1 + s) = b + t * (U.v ⬝ᵥ h) := by rw [hs]; field_simp
    have up : w' - w ≤ t * |rw ⬝ᵥ h| := by
      have a := gapLog_le (x := x) (x' := t * x') (b' := t * (U.v ⬝ᵥ h)) hτ hθ (by rw [← ebs]; exact b1)
      rw [← ebs] at a
      have c : t * x' + pull τ b * (t * (U.v ⬝ᵥ h)) = t * (rw ⬝ᵥ h) := by rw [ew]; ring
      have := mul_le_mul_of_nonneg_left (le_abs_self (rw ⬝ᵥ h)) t0
      linarith
    have up' : w' - w ≤ t * reach (U.least θ) rw := up.trans (mul_le_mul_of_nonneg_left (R _) t0)
    -- the two factors
    have f1 : exp (-(1.72 * exp w * reach (U.least θ) rw * t)) * eps w ≤ eps w' := by
      have e : w' = w + (w' - w) := by ring
      rcases le_total (w' - w) 0 with hd | hd
      · rw [e]
        exact (mul_le_of_le_one_left (eps_pos w).le (exp_le_one_iff.2 (neg_nonpos.2 (by positivity)))).trans ((eps_slow w (w' - w)).1 hd)
      · have d1 : w' - w ≤ 1 := up'.trans ((mul_le_mul_of_nonneg_right tT r0).trans wit)
        rw [e]
        refine (mul_le_mul_of_nonneg_right (less ?_) (eps_pos w).le).trans ((eps_slow w (w' - w)).2 hd)
        calc exp w * (exp (w' - w) - 1) ≤ exp w * (1.72 * (w' - w)) := mul_le_mul_of_nonneg_left (chord hd d1) (exp_pos w).le
          _ ≤ exp w * (1.72 * (t * reach (U.least θ) rw)) := by have := exp_pos w; gcongr
          _ = _ := by ring
    have f2 : exp (-((2 + τ * b) * U.sigma θ * t)) * ownBend τ b ≤ ownBend τ (b * (1 + s)) := by
      have a := LS.End.bend_slow (e := .gap τ) hτ hθ s1 (D0 := τ * b) (by positivity) le_rfl
      rw [← ownBend_eq, ← ownBend_eq] at a
      refine (mul_le_mul_of_nonneg_right (less ?_) (ownBend_pos hτ hθ).le).trans a
      rw [mul_assoc]; exact mul_le_mul_of_nonneg_left as (by positivity)
    have f : exp (-(Λ * t)) * (eps w * ownBend τ b) ≤ eps w' * ownBend τ (b * (1 + s)) := by
      have a := mul_le_mul f1 f2 (mul_nonneg (exp_pos _).le (ownBend_pos hτ hθ).le) (eps_pos w').le
      refine le_trans ?_ a
      have e : exp (-(1.72 * exp w * reach (U.least θ) rw * t)) * eps w * (exp (-((2 + τ * b) * U.sigma θ * t)) * ownBend τ b) =
          exp (-(((2 + τ * b) * U.sigma θ + 1.72 * exp w * reach (U.least θ) rw) * t)) * (eps w * ownBend τ b) := by
        rw [show -(((2 + τ * b) * U.sigma θ + 1.72 * exp w * reach (U.least θ) rw) * t) =
          -(1.72 * exp w * reach (U.least θ) rw * t) + -((2 + τ * b) * U.sigma θ * t) by ring, exp_add]; ring
      rw [e]
      exact mul_le_mul_of_nonneg_right (less (mul_le_mul_of_nonneg_right key.2 t0)) (mul_pos (eps_pos w) (ownBend_pos hτ hθ)).le
    calc _ = exp (-(Λ * t)) * exp x * x' ^ 2 + exp (-(Λ * t)) * (eps w * ownBend τ b) * (U.v ⬝ᵥ h) ^ 2 := by ring
      _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_right (wexp key.1) (sq_nonneg _)) (mul_le_mul_of_nonneg_right f (sq_nonneg _))

/-- **Theorem 3** for the sum over the units. -/
theorem Units.look (hU : U.Legal) (hH : (U.least θ).PosDef) (hθ : 0 < U.v ⬝ᵥ θ) {Λ : ℝ} (hσ : 2 * U.sigma θ ≤ Λ) (hΛ : ∀ i, U.Listed θ Λ i)
    (hu : reach (U.least θ) (U.bowl.grad θ) * Λ ≤ 1 / 2) (hW : ∀ i, U.Within θ (-log (1 - reach (U.least θ) (U.bowl.grad θ) * Λ) / Λ) i) :
    ∃ θs, U.bowl.Lowest θs ∧ (∀ θ', U.bowl.Lowest θ' → θ' = θs) ∧
      U.bowl.G θ - U.bowl.G θs ≤ Bowl.offBy (reach (U.least θ) (U.bowl.grad θ) * Λ) / Λ ^ 2 ∧
      len (U.least θ) (θs - θ) ≤ -log (1 - reach (U.least θ) (U.bowl.grad θ) * Λ) / Λ := by
  have v0 : U.v ≠ 0 := fun e => by rw [e, zero_dotProduct] at hθ; exact lt_irrefl _ hθ
  have r0 : 0 < reach (U.least θ) U.v := sqrt_pos.2 (by simpa using hH.inv.dotProduct_mulVec_pos v0)
  have L0 : 0 < Λ := lt_of_lt_of_le (mul_pos two_pos (div_pos r0 hθ)) hσ
  refine (U.good hU (U.determined_of_least hH)).look hθ hH L0 hu (U.slow hU hH hθ hσ hΛ ?_ hW)
  rw [mul_div_cancel₀ _ L0.ne']
  have : log (1 / 2) ≤ log (1 - reach (U.least θ) (U.bowl.grad θ) * Λ) := log_le_log (by norm_num) (by linarith)
  rw [one_div, log_inv] at this
  linarith [log_two_lt_d9]

end Surpyval.WeibullRegressions

#print axioms Surpyval.WeibullRegressions.Units.convexOn
#print axioms Surpyval.WeibullRegressions.Units.edge
#print axioms Surpyval.WeibullRegressions.Units.look
