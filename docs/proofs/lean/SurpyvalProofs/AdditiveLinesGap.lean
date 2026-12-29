import SurpyvalProofs.AdditiveLinesBest

/-!
# Additive hazards with an Exponential or a Rayleigh baseline: how far below the best the fit in hand can be

Theorem A14 of `docs/proofs/additive_distributional.rst` (`line_gap`), and the lemma below it, that numbers which a computer found to solve the linear system nearly
have numbers next to them that solve it (`level_near`). The page takes a fixed point of Brouwer's for that; here the matrix is inverted.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveLinesGap

open Surpyval.AdditiveLines Surpyval.AdditiveLinesBest

/-- A concave function is nowhere above its tangent planes. -/
lemma below_tangent {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {S : Set E} {f : E → ℝ} (hf : ConcaveOn ℝ S f) {q v : E} (hq : q ∈ S)
    (hv : v ∈ S) {s : E →L[ℝ] ℝ} (h : HasFDerivAt f s q) : f v ≤ f q + s (v - q) := by
  have h1 : Tendsto (fun t : ℝ => t⁻¹ * (f (q + t • (v - q)) - f q)) (𝓝[>] 0) (𝓝 (s (v - q))) := by
    have := h.hasLineDerivAt (v - q)
    have := this.tendsto_slope_zero_right
    simpa using this
  have h2 : ∀ᶠ t : ℝ in 𝓝[>] 0, f v - f q ≤ t⁻¹ * (f (q + t • (v - q)) - f q) := by
    filter_upwards [Ioo_mem_nhdsGT (zero_lt_one' ℝ)] with t ht
    have h3 := hf.2 hq hv (sub_nonneg.2 ht.2.le) ht.1.le (by ring)
    have e : (1 - t) • q + t • v = q + t • (v - q) := by rw [sub_smul, one_smul, smul_sub]; abel
    rw [e] at h3
    simp only [smul_eq_mul] at h3
    rw [← div_eq_inv_mul, le_div_iff₀ ht.1]; linarith
  have := ge_of_tendsto h1 h2
  linarith

variable {p : ℕ} {ι : Type*} [Fintype ι] {L : Line} {D : ι → EveryRow p}

/-- Each unit that is known to have failed has a number above 0: the hazard at its age, or its cumulative hazard over the range in which it was found failed. This is all that the
code asks of the points at which it lays planes: they can be a little outside the support. -/
def EventsAbove (L : Line) (D : ι → EveryRow p) (v : Par p) : Prop := ∀ i, (D i).known ≠ .running → 0 < (D i).dead L v

/-- The formula of the log-likelihood is concave wherever these numbers are above 0, in the support or not. -/
lemma concave_events_above (L : Line) (hD : ∀ i, (D i).Legal) : ConcaveOn ℝ {v | EventsAbove L D v} (logLik L D) := by
  have hc : Convex ℝ {v | EventsAbove L D v} := fun v hv w hw a b ha hb hab i hi =>
    convex_Ioi (𝕜 := ℝ) (0 : ℝ) |>.is_linear_preimage ((D i).dead L).isLinear (hv i hi) (hw i hi) ha hb hab
  have h1 : ConcaveOn ℝ {v | EventsAbove L D v} fun v => ∑ i, (D i).n * (D i).gain ((D i).dead L v) := by
    refine ⟨hc, fun v hv w hw a b ha hb hab => ?_⟩
    simp only [smul_eq_mul]
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    by_cases hi : (D i).known = .running
    · simp [gain_running hi]
    · have : a * (D i).gain ((D i).dead L v) + b * (D i).gain ((D i).dead L w) ≤ (D i).gain (a * (D i).dead L v + b * (D i).dead L w) :=
        (gain_strictConcave hi).concaveOn.2 (hv i hi) (hw i hi) ha hb hab
      rw [map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
      nlinarith [(hD i).1]
  refine ⟨hc, fun v hv w hw a b ha hb hab => ?_⟩
  have h2 := h1.2 hv hw ha hb hab
  have h3 : ∑ i, (D i).n * (D i).alive L (a • v + b • w) = a * ∑ i, (D i).n * (D i).alive L v + b * ∑ i, (D i).n * (D i).alive L w := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]; ring
  simp only [smul_eq_mul, logLik] at h2 ⊢
  rw [h3]; linarith

/-- **Theorem A14** of additive_distributional.rst. Take points `q j` of the free parameters at which every failure's number is above 0 (in the support or not), with the
slopes `s j` of the log-likelihood, the fit `v'` with the slope `s'`, and limits `c k` of the support. If weights `w` that add to 1 and numbers `m ≥ 0` make the slopes and the limits level in every free direction, then no
member is higher than the fit by more than a sum that these numbers give. -/
theorem line_gap (hD : ∀ i, (D i).Legal) {v0 : Par p} {W : Submodule ℝ (Par p)} {J K : Type*} [Fintype J] [Fintype K]
    {q : J → Par p} (hq : ∀ j, EventsAbove L D (q j)) {s : J → Par p →L[ℝ] ℝ} (hs : ∀ j, HasFDerivAt (logLik L D) (s j) (q j))
    {v' : Par p} (hv' : v' - v0 ∈ W ∧ Finite L D v') {s' : Par p →L[ℝ] ℝ} (hs' : HasFDerivAt (logLik L D) s' v')
    {c : K → Par p →ₗ[ℝ] ℝ} (hc : ∀ k v, InSupport L D v → 0 ≤ c k v) {w : J → ℝ} (hw : ∀ j, 0 ≤ w j) (hw1 : ∑ j, w j = 1) {m : K → ℝ}
    (hm : ∀ k, 0 ≤ m k) (hlevel : ∀ d ∈ W, ∑ j, w j * s j d + ∑ k, m k * c k d = 0) {v : Par p} (hv : v - v0 ∈ W ∧ Finite L D v) :
    logLik L D v ≤ logLik L D v' + ∑ j, w j * (s' - s j) (q j - v') + ∑ k, m k * c k v' := by
  have hconc := concave_events_above L hD
  have h1 : ∀ j, logLik L D v ≤ logLik L D v' + s' (q j - v') + s j (v - q j) := fun j => by
    have a1 := below_tangent hconc (hq j) hv.2.2 (hs j)
    have a2 := below_tangent hconc hv'.2.2 (hq j) hs'
    linarith
  have h2 : logLik L D v ≤ ∑ j, w j * (logLik L D v' + s' (q j - v') + s j (v - q j)) := by
    calc logLik L D v = ∑ j, w j * logLik L D v := by rw [← Finset.sum_mul, hw1, one_mul]
      _ ≤ _ := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (h1 j) (hw j)
  have h3 : 0 ≤ ∑ k, m k * c k v := Finset.sum_nonneg fun k _ => mul_nonneg (hm k) (hc k v hv.2.1)
  have h4 := hlevel (v - v') (by have := W.sub_mem hv.1 hv'.1; rwa [sub_sub_sub_cancel_right] at this)
  have e1 : ∑ k, m k * c k (v - v') = ∑ k, m k * c k v - ∑ k, m k * c k v' := by
    rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun k _ => by rw [map_sub]; ring
  have e2 : ∑ j, w j * (logLik L D v' + s' (q j - v') + s j (v - q j)) =
      logLik L D v' + ∑ j, w j * (s' - s j) (q j - v') + ∑ j, w j * s j (v - v') := by
    have : logLik L D v' = ∑ j, w j * logLik L D v' := by rw [← Finset.sum_mul, hw1, one_mul]
    nth_rewrite 2 [this]
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    have : s j (v - v') = s j (v - q j) + s j (q j - v') := by rw [← map_add]; congr 1; abel
    rw [this]; simp only [_root_.sub_apply]; ring
  rw [e2] at h2
  rw [e1] at h4
  linarith

omit [Fintype ι] in
/-- The limits that the code uses are among those of `line_gap`: `λ`, and each hazard and cumulative hazard that the package asks not to be below 0. -/
lemma limits_nonneg (L : Line) (D : ι → EveryRow p) (k : Option (ι × Fin 5)) (v : Par p) (hv : InSupport L D v) :
    0 ≤ (k.elim (LinearMap.fst ℝ ℝ (Fin p → ℝ)) fun q => limits L (D q.1) q.2) v := by
  cases k with
  | none => exact hv.1
  | some q => exact (allows_iff L _ v).1 (hv.2 q.1) q.2

/-- The log-likelihood has a slope wherever every failure's number is above 0, so `line_gap` can be used at any such point. -/
lemma line_has_slope {v : Par p} (hv : EventsAbove L D v) : ∃ s : Par p →L[ℝ] ℝ, HasFDerivAt (logLik L D) s v := by
  have h1 : ∀ i, DifferentiableAt ℝ (fun v => (D i).gain ((D i).dead L v)) v := fun i => by
    have hc : DifferentiableAt ℝ (fun v => (D i).dead L v) v := (LinearMap.toContinuousLinearMap ((D i).dead L)).differentiableAt
    unfold EveryRow.gain
    cases hk : (D i).known with
    | failed => exact hc.log (hv i (by rw [hk]; simp)).ne'
    | foundBy b =>
      refine DifferentiableAt.log (hc.neg.exp.const_sub 1) ?_
      have := hv i (by rw [hk]; simp)
      have : 0 < 1 - exp (-(D i).dead L v) := by rw [sub_pos, exp_lt_one_iff]; linarith
      exact this.ne'
    | running => exact differentiableAt_const 0
  have h2 : DifferentiableAt ℝ (logLik L D) v := by
    unfold logLik
    refine DifferentiableAt.sub (DifferentiableAt.fun_sum fun i _ => (h1 i).const_mul _) (DifferentiableAt.fun_sum fun i _ => ?_)
    exact (LinearMap.toContinuousLinearMap ((D i).alive L)).differentiableAt.const_mul _
  exact ⟨_, h2.hasFDerivAt⟩

/-! ## Numbers next to those that the computer found -/

/-- Numbers `y ≥ 0` that are at most a small matrix times themselves are 0. -/
lemma small_matrix {n : Type*} [Fintype n] {P : Matrix n n ℝ} (hP : ∀ i j, 0 ≤ P i j) {ω : n → ℝ} (hω : ∀ i, 0 < ω i) (hsmall : ∀ i, 2 * (P *ᵥ ω) i < ω i) {y : n → ℝ}
    (hy : ∀ i, y i ≤ (P *ᵥ fun j => max (y j) 0) i) (i : n) : y i ≤ 0 := by
  have hne : (Finset.univ : Finset n).Nonempty := ⟨i, Finset.mem_univ i⟩
  obtain ⟨k, -, hk⟩ := Finset.exists_max_image Finset.univ (fun j => y j / ω j) hne
  by_contra hi
  set t := y k / ω k with ht
  have ht0 : 0 < t := (div_pos (not_le.1 hi) (hω i)).trans_le (hk i (Finset.mem_univ i))
  have h1 : ∀ j, max (y j) 0 ≤ t * ω j := fun j => max_le (by have := hk j (Finset.mem_univ j); rwa [div_le_iff₀ (hω j)] at this) (mul_nonneg ht0.le (hω j).le)
  have h2 : (P *ᵥ fun j => max (y j) 0) k ≤ t * (P *ᵥ ω) k := by
    simp only [mulVec, dotProduct, Finset.mul_sum]
    exact Finset.sum_le_sum fun j _ => by nlinarith [mul_le_mul_of_nonneg_left (h1 j) (hP k j)]
  have h3 : y k = t * ω k := by rw [ht]; field_simp [(hω k).ne']
  have h4 := hy k
  have h5 := hsmall k
  nlinarith [hω k]

/-- The lemma below **Theorem A14** of additive_distributional.rst. A linear system `C ω = τ` was solved nearly, with a matrix `C'` that is off by at most `E`. `T` undoes
`C'` from the right, and `κ` is what `T` makes of the error. If all numbers found are above 0 and `2 κ` is below them, some numbers above 0, at most `2 κ` away, solve it exactly. -/
theorem level_near {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] {C C' E : Matrix m n ℝ} {T : Matrix n m ℝ} {τ : m → ℝ} {ω κ : n → ℝ}
    (hE : ∀ i j, |C i j - C' i j| ≤ E i j) (hT : C' * T = 1) (hω : ∀ i, 0 < ω i)
    (hκ : ∀ i, κ i = ∑ j, |T i j| * (|τ j - (C' *ᵥ ω) j| + (E *ᵥ ω) j)) (h : ∀ i, 2 * κ i < ω i) :
    ∃ ω' : n → ℝ, C *ᵥ ω' = τ ∧ ∀ i, 0 < ω' i ∧ ω' i ≤ ω i + 2 * κ i := by
  classical
  have hE0 : ∀ i j, 0 ≤ E i j := fun i j => (abs_nonneg _).trans (hE i j)
  let P : Matrix n n ℝ := fun i k => ∑ j, |T i j| * E j k
  have hP0 : ∀ i k, 0 ≤ P i k := fun i k => Finset.sum_nonneg fun j _ => mul_nonneg (abs_nonneg _) (hE0 j k)
  have hPe : ∀ x : n → ℝ, ∀ i, (P *ᵥ x) i = ∑ j, |T i j| * (E *ᵥ x) j := by
    intro x i
    simp only [P, mulVec, dotProduct, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => by ring
  have hPmono : ∀ x x' : n → ℝ, (∀ j, x j ≤ x' j) → ∀ i, (P *ᵥ x) i ≤ (P *ᵥ x') i := fun x x' hx i =>
    Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hx j) (hP0 i j)
  -- what the error in the matrix does to any column
  have hdiff : ∀ x : n → ℝ, ∀ j, |((C' - C) *ᵥ x) j| ≤ (E *ᵥ fun k => |x k|) j := by
    intro x j
    simp only [mulVec, dotProduct]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => ?_)
    rw [abs_mul, Matrix.sub_apply, abs_sub_comm]
    exact mul_le_mul_of_nonneg_right (hE j k) (abs_nonneg _)
  have hTle : ∀ (u u' : m → ℝ), (∀ j, |u j| ≤ u' j) → ∀ i, |(T *ᵥ u) i| ≤ ∑ j, |T i j| * u' j := by
    intro u u' hu i
    simp only [mulVec, dotProduct]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hu j) (abs_nonneg _)
  have hN : ∀ x : n → ℝ, ∀ i, |(T *ᵥ ((C' - C) *ᵥ x)) i| ≤ (P *ᵥ fun k => |x k|) i := fun x i => by
    rw [hPe]; exact hTle _ _ (hdiff x) i
  have hPκ : ∀ i, (P *ᵥ ω) i ≤ κ i := fun i => by
    rw [hPe, hκ]
    exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (by linarith [abs_nonneg (τ j - (C' *ᵥ ω) j)]) (abs_nonneg _)
  have hsmall : ∀ i, 2 * (P *ᵥ ω) i < ω i := fun i => by linarith [hPκ i, h i]
  -- the map `δ ↦ δ - T (C' - C) δ` takes only 0 to 0, so it reaches everything
  let N : (n → ℝ) →ₗ[ℝ] (n → ℝ) := LinearMap.id - (T * (C' - C)).mulVecLin
  have hNe : ∀ x, N x = x - T *ᵥ ((C' - C) *ᵥ x) := fun x => by
    simp only [N, LinearMap.sub_apply, LinearMap.id_apply, mulVecLin_apply, mulVec_mulVec]
  have hinj : Function.Injective N := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    intro x hx
    rw [hNe, sub_eq_zero] at hx
    have h1 : ∀ i, |x i| ≤ 0 := small_matrix hP0 hω hsmall fun i => by
      have := hN x i
      rw [← hx] at this
      have e : (fun k => max |x k| 0) = fun k => |x k| := funext fun k => max_eq_left (abs_nonneg (x k))
      rw [e]; exact this
    ext i
    exact abs_eq_zero.1 (le_antisymm (h1 i) (abs_nonneg _))
  obtain ⟨δ, hδ⟩ := (LinearMap.injective_iff_surjective.1 hinj) (T *ᵥ (τ - C *ᵥ ω))
  rw [hNe, sub_eq_iff_eq_add, ← mulVec_add] at hδ
  have h1 : C' *ᵥ δ = τ - C *ᵥ ω + (C' - C) *ᵥ δ := by
    conv_lhs => rw [hδ, mulVec_mulVec, hT, one_mulVec]
  have h2 : C *ᵥ (ω + δ) = τ := by
    rw [sub_mulVec] at h1
    rw [mulVec_add]
    have h3 : (0 : m → ℝ) = τ - C *ᵥ ω - C *ᵥ δ := by
      have := sub_eq_zero.2 h1
      rw [← neg_eq_zero, neg_sub] at this
      rw [← this]; abel
    have := sub_eq_zero.1 (h3.symm.trans rfl |>.trans rfl : τ - C *ᵥ ω - C *ᵥ δ = 0)
    rw [← this]; abel
  have h4 : ∀ i, |δ i| ≤ κ i + (P *ᵥ fun k => |δ k|) i := by
    intro i
    have e : δ = T *ᵥ ((τ - C' *ᵥ ω) + (C' - C) *ᵥ ω) + T *ᵥ ((C' - C) *ᵥ δ) := by
      conv_lhs => rw [hδ, mulVec_add]
      congr 2
      rw [sub_mulVec]; abel
    have h5 : |(T *ᵥ ((τ - C' *ᵥ ω) + (C' - C) *ᵥ ω)) i| ≤ κ i := by
      rw [hκ]
      refine hTle _ _ (fun j => ?_) i
      have h6 := hdiff ω j
      simp only [abs_of_pos (hω _)] at h6
      exact (abs_add_le _ _).trans (add_le_add le_rfl h6)
    calc |δ i| = |(T *ᵥ ((τ - C' *ᵥ ω) + (C' - C) *ᵥ ω)) i + (T *ᵥ ((C' - C) *ᵥ δ)) i| := by
          rw [← Pi.add_apply, ← e]
      _ ≤ _ := (abs_add_le _ _).trans (add_le_add h5 (hN δ i))
  have h7 : ∀ i, |δ i| - 2 * κ i ≤ 0 := by
    refine small_matrix hP0 hω hsmall fun i => ?_
    have h8 : (P *ᵥ fun k => |δ k|) i ≤ (P *ᵥ fun k => ω k + max (|δ k| - 2 * κ k) 0) i :=
      hPmono _ _ (fun k => by linarith [h k, le_max_left (|δ k| - 2 * κ k) 0]) i
    have h9 : (P *ᵥ fun k => ω k + max (|δ k| - 2 * κ k) 0) i = (P *ᵥ ω) i + (P *ᵥ fun k => max (|δ k| - 2 * κ k) 0) i :=
      congrFun (mulVec_add P ω fun k => max (|δ k| - 2 * κ k) 0) i
    linarith [h4 i, hPκ i]
  refine ⟨ω + δ, h2, fun i => ?_⟩
  have h10 := h7 i
  have h11 := abs_le.1 (by linarith : |δ i| ≤ 2 * κ i)
  simp only [Pi.add_apply]
  exact ⟨by linarith [h i], by linarith⟩

end Surpyval.AdditiveLinesGap

#print axioms Surpyval.AdditiveLinesGap.line_gap
#print axioms Surpyval.AdditiveLinesGap.level_near
