import SurpyvalProofs.GeneralBest

/-!
# The best over the rest, bounded

`docs/proofs/gamma_beta_gompertz.rst`, Theorem 16: how an upper bound of the best over the rest is found at one number `s`, from the slope at a single point.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.GammaBetaGompertzRest

/-- A concave function of one number is below its tangent. -/
lemma below_tangent {I : Set ℝ} {φ : ℝ → ℝ} (hφ : ConcaveOn ℝ I φ) {c0 c g : ℝ} (h0 : c0 ∈ I) (hc : c ∈ I) (d0 : HasDerivAt φ g c0) : φ c ≤ φ c0 + g * (c - c0) := by
  refine GeneralBest.le_tangent hφ h0 hc ?_
  have h1 : HasDerivAt (fun t : ℝ => c0 + t • (c - c0)) (c - c0) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (c - c0)).const_add c0
  have h2 : c0 + (0 : ℝ) • (c - c0) = c0 := by simp
  exact HasDerivAt.comp (0 : ℝ) (by rw [h2]; exact d0) h1

/-- **Theorem 16 (a)** of gamma_beta_gompertz.rst: a concave function of one number that rises at `c₀` and falls at `c₁` is nowhere higher than the point where its tangents at the two cross. -/
theorem below_crossing {I : Set ℝ} {φ : ℝ → ℝ} (hφ : ConcaveOn ℝ I φ) {c0 c1 g0 g1 : ℝ} (h0 : c0 ∈ I) (h1 : c1 ∈ I) (d0 : HasDerivAt φ g0 c0) (d1 : HasDerivAt φ g1 c1) (hg0 : 0 < g0) (hg1 : g1 < 0) {z : ℝ}
    (hz : φ c0 + g0 * (z - c0) = φ c1 + g1 * (z - c1)) : ∀ c ∈ I, φ c ≤ φ c0 + g0 * (z - c0) := by
  intro c hc
  rcases le_total c z with h | h
  · have := below_tangent hφ h0 hc d0
    have h2 := mul_le_mul_of_nonneg_left h hg0.le
    linarith
  · have := below_tangent hφ h1 hc d1
    have h2 := mul_le_mul_of_nonpos_left h hg1.le
    linarith

section Rows

variable {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq κ] [DecidableEq ι]

/-- Next to `t₀` a row's term is below its tangent by its bend. -/
lemma row_below {f f1 f2 : ℝ → ℝ} {t0 δ W : ℝ} (d1 : ∀ t, |t - t0| ≤ δ → HasDerivAt f (f1 t) t) (d2 : ∀ t, |t - t0| ≤ δ → HasDerivAt f1 (f2 t) t) (hW : ∀ t, |t - t0| ≤ δ → W ≤ -f2 t) {t : ℝ} (ht : |t - t0| ≤ δ) :
    f t ≤ f t0 + f1 t0 * (t - t0) - W / 2 * (t - t0) ^ 2 := by
  have hδ : 0 ≤ δ := (abs_nonneg _).trans ht
  have mem : ∀ s, s ∈ Icc (t0 - δ) (t0 + δ) ↔ |s - t0| ≤ δ := fun s => by rw [abs_le]; constructor <;> rintro ⟨a, b⟩ <;> constructor <;> linarith
  have e1 : ∀ s, |s - t0| ≤ δ → HasDerivAt (fun s => f s + W / 2 * (s - t0) ^ 2) (f1 s + W * (s - t0)) s := fun s hs => by
    refine ((d1 s hs).add ((((hasDerivAt_id s).sub_const t0).pow 2).const_mul (W / 2))).congr_deriv ?_
    simp only [id]; ring
  have e2 : ∀ s, |s - t0| ≤ δ → HasDerivAt (fun s => f1 s + W * (s - t0)) (f2 s + W) s := fun s hs => by
    refine ((d2 s hs).add (((hasDerivAt_id s).sub_const t0).const_mul W)).congr_deriv ?_
    ring
  have hc : ConcaveOn ℝ (Icc (t0 - δ) (t0 + δ)) fun s => f s + W / 2 * (s - t0) ^ 2 := by
    have inn : ∀ s ∈ interior (Icc (t0 - δ) (t0 + δ)), |s - t0| ≤ δ := fun s hs => (mem s).1 (interior_subset hs)
    refine concaveOn_of_hasDerivWithinAt2_nonpos (convex_Icc _ _) (fun s hs => (e1 s ((mem s).1 hs)).continuousAt.continuousWithinAt) (fun s hs => (e1 s (inn s hs)).hasDerivWithinAt) (fun s hs => (e2 s (inn s hs)).hasDerivWithinAt) fun s hs => ?_
    linarith [hW s (inn s hs)]
  have h0 : |t0 - t0| ≤ δ := by simpa using hδ
  have := below_tangent hc ((mem t0).2 h0) ((mem t).2 ht) (e1 t0 h0)
  simp only [sub_self] at this
  nlinarith

variable (X : Matrix ι κ ℝ) (W : ι → ℝ)

/-- The page's `M`, the sum of `W_i X_iᵀ X_i`. -/
noncomputable def bend : Matrix κ κ ℝ := Xᵀ * diagonal W * X

lemma bend_apply (e v : κ → ℝ) : e ⬝ᵥ bend X W *ᵥ v = ∑ i, W i * (X i ⬝ᵥ e) * (X i ⬝ᵥ v) := by
  rw [bend, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]
  simp only [dotProduct, mulVec_diagonal]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [mulVec, dotProduct]; ring

variable {X W}

/-- What the inverse does: `(y, M e) = (a, e)` for `y = M⁻¹ a`. -/
lemma inverse_apply (hM : (bend X W).PosDef) (a e : κ → ℝ) : (bend X W)⁻¹ *ᵥ a ⬝ᵥ bend X W *ᵥ e = a ⬝ᵥ e := by
  have hu : IsUnit (bend X W).det := hM.det_pos.ne'.isUnit
  have symm : ∀ u v : κ → ℝ, u ⬝ᵥ bend X W *ᵥ v = v ⬝ᵥ bend X W *ᵥ u := fun u v => by rw [bend_apply, bend_apply]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [symm, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec, dotProduct_comm]

lemma form_pos (hM : (bend X W).PosDef) {e : κ → ℝ} (he : e ≠ 0) : 0 < e ⬝ᵥ bend X W *ᵥ e := by
  have := hM.dotProduct_mulVec_pos he
  simpa using this

lemma form_nonneg (hM : (bend X W).PosDef) (e : κ → ℝ) : 0 ≤ e ⬝ᵥ bend X W *ᵥ e := by
  by_cases he : e = 0
  · simp [he]
  · exact (form_pos hM he).le

lemma inverse_nonneg (hM : (bend X W).PosDef) (a : κ → ℝ) : 0 ≤ a ⬝ᵥ (bend X W)⁻¹ *ᵥ a := by
  rw [← inverse_apply hM]; exact form_nonneg hM _

/-- Schwarz's inequality for `M`. -/
lemma schwarz (hM : (bend X W).PosDef) (a e : κ → ℝ) : (a ⬝ᵥ e) ^ 2 ≤ (a ⬝ᵥ (bend X W)⁻¹ *ᵥ a) * (e ⬝ᵥ bend X W *ᵥ e) := by
  set y := (bend X W)⁻¹ *ᵥ a with hy
  have h1 : ∀ e, y ⬝ᵥ bend X W *ᵥ e = a ⬝ᵥ e := inverse_apply hM a
  set d := a ⬝ᵥ y with hd
  set b := a ⬝ᵥ e with hb
  have symm : e ⬝ᵥ bend X W *ᵥ y = b := by rw [bend_apply, hb, ← h1, bend_apply]; exact Finset.sum_congr rfl fun i _ => by ring
  have h2 := form_nonneg hM (d • e - b • y)
  have e2 : (d • e - b • y) ⬝ᵥ bend X W *ᵥ (d • e - b • y) = d * (d * (e ⬝ᵥ bend X W *ᵥ e) - b ^ 2) := by
    rw [mulVec_sub, mulVec_smul, mulVec_smul, sub_dotProduct, dotProduct_sub, dotProduct_sub]
    simp only [smul_dotProduct, dotProduct_smul, smul_eq_mul, symm, h1, ← hd, ← hb]; ring
  rw [e2] at h2
  rcases eq_or_lt_of_le (inverse_nonneg hM a : 0 ≤ d) with h | h
  · have : y = 0 := by
      by_contra hc
      have := form_pos hM hc
      rw [h1] at this; linarith
    have hb0 : b = 0 := by rw [hb, ← h1, this, zero_dotProduct]
    rw [hb0]; change (0 : ℝ) ^ 2 ≤ d * _; rw [show d = 0 from h.symm]; simp
  · have := nonneg_of_mul_nonneg_right h2 h
    linarith

/-- A concave function that has fallen by the same amount wherever a way out from `c` leaves a bounded set goes to minus infinity. -/
lemma falls_away {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [ProperSpace E] {φ : E → ℝ} (hφ : ConcaveOn ℝ univ φ) {c : E} {η R : ℝ} (hη : 0 < η) (hR : ∀ x, R < ‖x - c‖ → ∃ s ∈ Ioc (0 : ℝ) 1, s * ‖x - c‖ ≤ R ∧ φ (c + s • (x - c)) ≤ φ c - η) :
    Tendsto φ (cocompact E) atBot := by
  have far : Tendsto (fun x => ‖x - c‖) (cocompact E) atTop := by
    refine tendsto_atTop_mono (fun x => norm_sub_norm_le x c) (tendsto_atTop_add_const_right _ _ (tendsto_norm_cocompact_atTop))
  have R0 : 0 ≤ max R 1 := by positivity
  have bound : ∀ᶠ x in cocompact E, φ x ≤ φ c - η / max R 1 * ‖x - c‖ := by
    filter_upwards [far.eventually_gt_atTop R] with x hx
    obtain ⟨s, hs, h1, h2⟩ := hR x hx
    have h3 := hφ.2 (mem_univ c) (mem_univ x) (by linarith [hs.2] : 0 ≤ 1 - s) hs.1.le (by ring)
    have e : (1 - s) • c + s • x = c + s • (x - c) := by rw [sub_smul, smul_sub, one_smul]; abel
    rw [e] at h3; simp only [smul_eq_mul] at h3
    have h4 : s * φ x ≤ s * φ c - η := by linarith
    have h5 : s * ‖x - c‖ ≤ max R 1 := h1.trans (le_max_left _ _)
    have h6 : 0 < max R 1 := lt_of_lt_of_le one_pos (le_max_right _ _)
    have h7 : s * (η / max R 1 * ‖x - c‖) ≤ η := by
      calc s * (η / max R 1 * ‖x - c‖) = η / max R 1 * (s * ‖x - c‖) := by ring
        _ ≤ η / max R 1 * max R 1 := mul_le_mul_of_nonneg_left h5 (by positivity)
        _ = η := div_mul_cancel₀ _ h6.ne'
    have h8 : s * φ x ≤ s * (φ c - η / max R 1 * ‖x - c‖) := by linarith
    exact le_of_mul_le_mul_left h8 hs.1
  refine tendsto_atBot_mono' _ bound ?_
  have h6 : 0 < η / max R 1 := div_pos hη (lt_of_lt_of_le one_pos (le_max_right _ _))
  exact tendsto_atBot_add_const_left _ (φ c) (tendsto_neg_atTop_atBot.comp (far.const_mul_atTop h6)) |>.congr fun x => by simp [sub_eq_add_neg]

/-- **Theorem 16 (b)** of gamma_beta_gompertz.rst. `φ(c) = ∑ φ_i(X_i c)` with concave `φ_i`, whose second derivatives are at most `-W_i` where `X_i c` is within `δ > 0` of its value at `c₀`; `M = ∑ W_i X_iᵀ X_i` is positive definite, `g` is the slope at `c₀` and `R² = gᵀ M⁻¹ g`. If
`2 R (X_i M⁻¹ X_iᵀ)^(1/2) ≤ δ` for every row, `φ` is nowhere more than `R² / 2` above `φ(c₀)`, and it goes to minus infinity as `c` leaves every bounded set. -/
theorem below_quadratic {f f1 f2 : ι → ℝ → ℝ} (hf : ∀ i, ConcaveOn ℝ univ (f i)) {c0 : κ → ℝ} {δ : ℝ} (hδ : 0 < δ) (d1 : ∀ i t, |t - X i ⬝ᵥ c0| ≤ δ → HasDerivAt (f i) (f1 i t) t) (d2 : ∀ i t, |t - X i ⬝ᵥ c0| ≤ δ → HasDerivAt (f1 i) (f2 i t) t)
    (hW : ∀ i t, |t - X i ⬝ᵥ c0| ≤ δ → W i ≤ -f2 i t) (hM : (bend X W).PosDef) {g : κ → ℝ} (hg : g = ∑ i, f1 i (X i ⬝ᵥ c0) • X i) {R : ℝ} (hR : R = √(g ⬝ᵥ (bend X W)⁻¹ *ᵥ g)) (hstep : ∀ i, 2 * R * √(X i ⬝ᵥ (bend X W)⁻¹ *ᵥ X i) ≤ δ) :
    (∀ c, ∑ i, f i (X i ⬝ᵥ c) ≤ ∑ i, f i (X i ⬝ᵥ c0) + R ^ 2 / 2) ∧ Tendsto (fun c : κ → ℝ => ∑ i, f i (X i ⬝ᵥ c)) (cocompact (κ → ℝ)) atBot := by
  set φ : (κ → ℝ) → ℝ := fun c => ∑ i, f i (X i ⬝ᵥ c) with hφd
  have R0 : 0 ≤ R := hR ▸ sqrt_nonneg _
  have R2 : R ^ 2 = g ⬝ᵥ (bend X W)⁻¹ *ᵥ g := by rw [hR, sq_sqrt (inverse_nonneg hM g)]
  have conc : ConcaveOn ℝ univ φ := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    simp only [hφd, smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    have := (hf i).2 (mem_univ (X i ⬝ᵥ x)) (mem_univ (X i ⬝ᵥ y)) ha hb hab
    simpa [dotProduct_add, dotProduct_smul] using this
  -- the longest step within which every row's bend is known
  have near : ∀ {ρ : ℝ}, 0 ≤ ρ → (∀ i, ρ * √(X i ⬝ᵥ (bend X W)⁻¹ *ᵥ X i) ≤ δ) → ∀ e, e ⬝ᵥ bend X W *ᵥ e ≤ ρ ^ 2 → φ (c0 + e) ≤ φ c0 + g ⬝ᵥ e - (e ⬝ᵥ bend X W *ᵥ e) / 2 := fun {ρ} hρ hs e he => by
    have row : ∀ i, f i (X i ⬝ᵥ (c0 + e)) ≤ f i (X i ⬝ᵥ c0) + f1 i (X i ⬝ᵥ c0) * (X i ⬝ᵥ e) - W i / 2 * (X i ⬝ᵥ e) ^ 2 := fun i => by
      have h1 : |X i ⬝ᵥ e| ≤ δ := by
        refine (abs_le_of_sq_le_sq (?_ : (X i ⬝ᵥ e) ^ 2 ≤ (ρ * √(X i ⬝ᵥ (bend X W)⁻¹ *ᵥ X i)) ^ 2) (by positivity)).trans (hs i) |> fun h => h
        rw [mul_pow, sq_sqrt (inverse_nonneg hM _), mul_comm]
        exact (schwarz hM (X i) e).trans (mul_le_mul_of_nonneg_left he (inverse_nonneg hM _))
      have e1 : X i ⬝ᵥ (c0 + e) - X i ⬝ᵥ c0 = X i ⬝ᵥ e := by rw [dotProduct_add]; ring
      have := row_below (d1 i) (d2 i) (hW i) (t := X i ⬝ᵥ (c0 + e)) (by rwa [e1])
      rwa [e1] at this
    have h2 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => row i
    have e2 : g ⬝ᵥ e = ∑ i, f1 i (X i ⬝ᵥ c0) * (X i ⬝ᵥ e) := by rw [hg, sum_dotProduct]; exact Finset.sum_congr rfl fun i _ => by rw [smul_dotProduct, smul_eq_mul]
    have e3 : (e ⬝ᵥ bend X W *ᵥ e) / 2 = ∑ i, W i / 2 * (X i ⬝ᵥ e) ^ 2 := by rw [bend_apply, Finset.sum_div]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [e2, e3]
    simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib] at h2
    exact h2
  have slope : ∀ e, g ⬝ᵥ e ≤ R * √(e ⬝ᵥ bend X W *ᵥ e) := fun e => by
    refine (le_abs_self _).trans (abs_le_of_sq_le_sq ?_ (by positivity))
    rw [mul_pow, sq_sqrt (form_nonneg hM e), R2]; exact schwarz hM g e
  -- a step above 0 and not below `2 R`
  obtain ⟨ρ, ρ0, hρR, hρ, hρ'⟩ : ∃ ρ : ℝ, 0 < ρ ∧ 2 * R ≤ ρ ∧ (∀ i, ρ * √(X i ⬝ᵥ (bend X W)⁻¹ *ᵥ X i) ≤ δ) ∧ (R = 0 ∨ ρ = 2 * R) := by
    rcases eq_or_lt_of_le R0 with h | h
    · set T := ∑ i, √(X i ⬝ᵥ (bend X W)⁻¹ *ᵥ X i) with hT
      have T0 : 0 ≤ T := Finset.sum_nonneg fun i _ => sqrt_nonneg _
      refine ⟨δ / (1 + T), by positivity, by rw [← h]; simp; positivity, fun i => ?_, .inl h.symm⟩
      have h1 : √(X i ⬝ᵥ (bend X W)⁻¹ *ᵥ X i) ≤ 1 + T := by
        have := Finset.single_le_sum (f := fun i => √(X i ⬝ᵥ (bend X W)⁻¹ *ᵥ X i)) (fun i _ => sqrt_nonneg _) (Finset.mem_univ i)
        simp only [← hT] at this; linarith
      rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
      exact mul_le_mul_of_nonneg_left h1 hδ.le
    · exact ⟨2 * R, by linarith, le_rfl, hstep, .inr rfl⟩
  have cont : Continuous fun e : κ → ℝ => e ⬝ᵥ bend X W *ᵥ e := by
    simp only [dotProduct]; fun_prop
  have cφ : Continuous φ := by
    simp only [hφd]
    refine continuous_finsetSum _ fun i _ => ?_
    have : Continuous (f i) := continuousOn_univ.1 ((hf i).continuousOn isOpen_univ)
    exact this.comp (continuous_finsetSum _ fun k _ => continuous_const.mul (continuous_apply k))
  -- where a way out from a point inside meets the edge
  have cross : ∀ e0 e : κ → ℝ, e0 ⬝ᵥ bend X W *ᵥ e0 ≤ ρ ^ 2 → ρ ^ 2 < e ⬝ᵥ bend X W *ᵥ e → ∃ s ∈ Icc (0 : ℝ) 1, (e0 + s • (e - e0)) ⬝ᵥ bend X W *ᵥ (e0 + s • (e - e0)) = ρ ^ 2 := fun e0 e h1 h2 => by
    have hc : ContinuousOn (fun s : ℝ => (e0 + s • (e - e0)) ⬝ᵥ bend X W *ᵥ (e0 + s • (e - e0))) (Icc 0 1) := (cont.comp (by fun_prop : Continuous fun s : ℝ => e0 + s • (e - e0))).continuousOn
    exact intermediate_value_Icc zero_le_one hc ⟨by simpa using h1, by simpa using h2.le⟩
  have edge : ∀ e, e ⬝ᵥ bend X W *ᵥ e = ρ ^ 2 → φ (c0 + e) ≤ φ c0 + R * ρ - ρ ^ 2 / 2 := fun e he => by
    have h1 := near ρ0.le hρ e he.le
    have h2 := slope e
    rw [he, sqrt_sq ρ0.le] at h2
    rw [he] at h1; linarith
  have edge0 : R * ρ - ρ ^ 2 / 2 ≤ 0 := by nlinarith
  constructor
  · intro c
    change φ c ≤ φ c0 + R ^ 2 / 2
    obtain ⟨e, rfl⟩ : ∃ e, c = c0 + e := ⟨c - c0, by abel⟩
    rcases le_or_gt (e ⬝ᵥ bend X W *ᵥ e) (ρ ^ 2) with h | h
    · have h1 := near ρ0.le hρ e h
      have h2 := slope e
      have h3 := sq_sqrt (form_nonneg hM e)
      nlinarith [sq_nonneg (√(e ⬝ᵥ bend X W *ᵥ e) - R)]
    · obtain ⟨s, hs, h1⟩ := cross 0 e (by simp; positivity) h
      simp only [zero_add, sub_zero] at h1
      have h2 := edge _ h1
      have s0 : 0 < s := lt_of_le_of_ne hs.1 fun h => by rw [← h] at h1; simp at h1; exact absurd h1.symm (by positivity)
      have h3 := conc.2 (mem_univ c0) (mem_univ (c0 + e)) (by linarith [hs.2] : 0 ≤ 1 - s) s0.le (by ring)
      have e1 : (1 - s) • c0 + s • (c0 + e) = c0 + s • e := by rw [sub_smul, smul_add, one_smul]; abel
      rw [e1] at h3; simp only [smul_eq_mul] at h3
      have h4 : s * φ (c0 + e) ≤ s * φ c0 := by linarith
      have := le_of_mul_le_mul_left h4 s0
      nlinarith [sq_nonneg R]
  · -- the set within the edge is bounded
    have ball : ∃ B, ∀ e : κ → ℝ, e ⬝ᵥ bend X W *ᵥ e ≤ ρ ^ 2 → ‖e‖ ≤ B := by
      refine ⟨∑ k, √((Pi.single k 1 : κ → ℝ) ⬝ᵥ (bend X W)⁻¹ *ᵥ Pi.single k 1) * ρ, fun e he => ?_⟩
      refine (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun k _ => by positivity)).2 fun k => ?_
      have h1 := schwarz hM (Pi.single k 1) e
      rw [single_one_dotProduct] at h1
      have h2 : |e k| ≤ √((Pi.single k 1 : κ → ℝ) ⬝ᵥ (bend X W)⁻¹ *ᵥ Pi.single k 1) * ρ := by
        refine abs_le_of_sq_le_sq ?_ (by positivity)
        rw [mul_pow, sq_sqrt (inverse_nonneg hM _)]
        exact h1.trans (mul_le_mul_of_nonneg_left he (inverse_nonneg hM _))
      exact h2.trans (Finset.single_le_sum (f := fun k => √((Pi.single k 1 : κ → ℝ) ⬝ᵥ (bend X W)⁻¹ *ᵥ Pi.single k 1) * ρ) (fun k _ => by positivity) (Finset.mem_univ k))
    obtain ⟨B, hB⟩ := ball
    -- a point inside that is above all of the edge
    obtain ⟨e0, h0, η, hη, hlow⟩ : ∃ e0, e0 ⬝ᵥ bend X W *ᵥ e0 ≤ ρ ^ 2 ∧ ∃ η > 0, ∀ e, e ⬝ᵥ bend X W *ᵥ e = ρ ^ 2 → φ (c0 + e) ≤ φ (c0 + e0) - η := by
      rcases hρ' with h | h
      · refine ⟨0, by simp; positivity, ρ ^ 2 / 2, by positivity, fun e he => ?_⟩
        have := edge e he
        rw [h] at this; simpa using this
      · have Rp : 0 < R := by linarith
        -- a short step up the slope
        set y := (bend X W)⁻¹ *ᵥ g with hy
        have gy : g ⬝ᵥ y = R ^ 2 := R2.symm
        have dφ : HasDerivAt (fun s : ℝ => φ (c0 + s • y)) (R ^ 2) 0 := by
          have h1 : HasDerivAt (fun s : ℝ => ∑ i, f i (X i ⬝ᵥ (c0 + s • y))) (∑ i, f1 i (X i ⬝ᵥ c0) * (X i ⬝ᵥ y)) 0 := by
            refine HasDerivAt.fun_sum fun i _ => ?_
            have h2 : HasDerivAt (fun s : ℝ => X i ⬝ᵥ (c0 + s • y)) (X i ⬝ᵥ y) 0 := by
              have : (fun s : ℝ => X i ⬝ᵥ (c0 + s • y)) = fun s => X i ⬝ᵥ c0 + s * (X i ⬝ᵥ y) := by ext s; rw [dotProduct_add, dotProduct_smul, smul_eq_mul]
              rw [this]; simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (X i ⬝ᵥ y)).const_add (X i ⬝ᵥ c0)
            have h3 := d1 i (X i ⬝ᵥ c0) (by simpa using hδ.le)
            have h4 : X i ⬝ᵥ (c0 + (0 : ℝ) • y) = X i ⬝ᵥ c0 := by simp
            exact HasDerivAt.comp (0 : ℝ) (by rw [h4]; exact h3) h2
          refine h1.congr_deriv ?_
          rw [← gy, hg, sum_dotProduct]; exact Finset.sum_congr rfl fun i _ => by rw [smul_dotProduct, smul_eq_mul]
        have up : ∀ᶠ s in 𝓝[>] (0 : ℝ), φ c0 < φ (c0 + s • y) := by
          have h1 := (hasDerivAt_iff_tendsto_slope.1 dφ).mono_left (nhdsWithin_mono (0 : ℝ) (fun x (hx : x ∈ Ioi (0 : ℝ)) => (ne_of_gt hx : x ≠ 0)))
          filter_upwards [h1.eventually (lt_mem_nhds (by positivity : 0 < R ^ 2)), self_mem_nhdsWithin] with s h2 hs
          rw [slope_def_field] at h2
          have := (div_pos_iff_of_pos_right (by simpa using hs : (0 : ℝ) < s - 0)).1 h2
          simpa using this
        have small : ∀ᶠ s in 𝓝[>] (0 : ℝ), (s • y) ⬝ᵥ bend X W *ᵥ (s • y) ≤ ρ ^ 2 := by
          have h1 : Tendsto (fun s : ℝ => (s • y) ⬝ᵥ bend X W *ᵥ (s • y)) (𝓝 0) (𝓝 0) := by
            have h2 : (fun s : ℝ => (s • y) ⬝ᵥ bend X W *ᵥ (s • y)) = fun s => s * (s * (y ⬝ᵥ bend X W *ᵥ y)) := by
              ext s; rw [mulVec_smul, dotProduct_smul, smul_dotProduct]; simp only [smul_eq_mul]
            rw [h2]
            exact Continuous.tendsto' (by fun_prop) _ _ (by simp)
          exact ((h1.eventually (gt_mem_nhds (by positivity : 0 < ρ ^ 2))).filter_mono nhdsWithin_le_nhds).mono fun s hs => hs.le
        obtain ⟨s, h1, h2⟩ := (up.and small).exists
        exact ⟨s • y, h2, φ (c0 + s • y) - φ c0, by linarith, fun e he => by have := edge e he; linarith⟩
    refine falls_away conc (c := c0 + e0) (η := η) (R := 2 * B) hη fun x hx => ?_
    obtain ⟨e, rfl⟩ : ∃ e, x = c0 + e := ⟨x - c0, by abel⟩
    have e1 : c0 + e - (c0 + e0) = e - e0 := by abel
    rw [e1] at hx ⊢
    have hout : ρ ^ 2 < e ⬝ᵥ bend X W *ᵥ e := by
      by_contra hc
      have := norm_sub_le e e0
      linarith [hB e (not_lt.1 hc), hB e0 h0]
    obtain ⟨s, hs, h1⟩ := cross e0 e h0 hout
    have h2 := hlow _ h1
    have s0 : 0 < s := lt_of_le_of_ne hs.1 fun h => by
      rw [← h] at h2; simp at h2; linarith
    refine ⟨s, ⟨s0, hs.2⟩, ?_, by rw [add_assoc]; exact h2⟩
    have h3 := norm_sub_le (e0 + s • (e - e0)) e0
    rw [add_sub_cancel_left, norm_smul, Real.norm_of_nonneg s0.le] at h3
    linarith [hB _ h1.le, hB e0 h0]

end Rows

end Surpyval.GammaBetaGompertzRest

#print axioms Surpyval.GammaBetaGompertzRest.below_crossing
#print axioms Surpyval.GammaBetaGompertzRest.below_quadratic
