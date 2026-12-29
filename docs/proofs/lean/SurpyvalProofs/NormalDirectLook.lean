import SurpyvalProofs.NormalDirectSteps

/-!
# How far off the lowest point is, from one look

Steps (2) and (3) of the proof of Theorem 3 of `docs/proofs/normal_direct.rst` (they are those of Theorem 3 of `weibull_direct_regressions.rst`), for any `Fall` of `NormalDirectSteps.lean`: if along every line from `θ` the second slope falls no faster than
`e^(-Λ t)`, and `u = λ Λ ≤ 1/2`, there is one lowest point, and `θ` is no further off than the page says.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.NormalDirectSteps

variable {m : Type*} [Fintype m] [DecidableEq m] {S : Fall m} {θ θ' h : m → ℝ}

/-- `|h| = √(h'Hh)`. -/
noncomputable def Fall.len (S : Fall m) (θ h : m → ℝ) : ℝ := √(h ⬝ᵥ (S.H θ *ᵥ h))

/-- `κ(r) = √(r'H⁻¹r)`. -/
noncomputable def Fall.reach (S : Fall m) (θ r : m → ℝ) : ℝ := √(r ⬝ᵥ ((S.H θ)⁻¹ *ᵥ r))

/-- `λ = √(g'H⁻¹g)`. -/
noncomputable def Fall.dec (S : Fall m) (θ : m → ℝ) : ℝ := S.reach θ (S.g θ)

/-- How far one goes at the most: `-log(1 - u) / Λ` with `u = λ Λ`. -/
noncomputable def Fall.far (S : Fall m) (θ : m → ℝ) (Λ : ℝ) : ℝ := -log (1 - S.dec θ * Λ) / Λ

/-- `u + (1 - u) log(1 - u)`. -/
noncomputable def offBy (u : ℝ) : ℝ := u + (1 - u) * log (1 - u)

lemma Fall.reach_nonneg (θ r : m → ℝ) : 0 ≤ S.reach θ r := sqrt_nonneg _

omit [DecidableEq m] in
lemma Fall.len_nonneg (θ h : m → ℝ) : 0 ≤ S.len θ h := sqrt_nonneg _

lemma Fall.reach_neg (θ r : m → ℝ) : S.reach θ (-r) = S.reach θ r := by simp [Fall.reach, mulVec_neg]

omit [DecidableEq m] in
lemma Fall.len_smul (θ h : m → ℝ) {c : ℝ} (hc : 0 ≤ c) : S.len θ (c • h) = c * S.len θ h := by
  have e : (c • h) ⬝ᵥ (S.H θ *ᵥ (c • h)) = c ^ 2 * (h ⬝ᵥ (S.H θ *ᵥ h)) := by
    rw [mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]; ring
  rw [Fall.len, e, sqrt_mul (sq_nonneg c), sqrt_sq hc, Fall.len]

omit [DecidableEq m] in
lemma Fall.len_sq (hH : (S.H θ).PosDef) (h : m → ℝ) : S.len θ h ^ 2 = h ⬝ᵥ (S.H θ *ᵥ h) :=
  sq_sqrt (by simpa using hH.posSemidef.dotProduct_mulVec_nonneg h)

omit [DecidableEq m] in
lemma Fall.len_pos (hH : (S.H θ).PosDef) (h0 : h ≠ 0) : 0 < S.len θ h := sqrt_pos.2 (by simpa using hH.dotProduct_mulVec_pos h0)

/-- `r'h` is at most `κ(r) |h|`. -/
lemma Fall.dot_le_reach (hH : (S.H θ).PosDef) (r h : m → ℝ) : |r ⬝ᵥ h| ≤ S.reach θ r * S.len θ h := by
  rw [Fall.reach, Fall.len]
  set H := S.H θ with hHd
  have hu : IsUnit H.det := hH.det_pos.ne'.isUnit
  have sym : ∀ a b : m → ℝ, a ⬝ᵥ (H *ᵥ b) = b ⬝ᵥ (H *ᵥ a) := fun a b => by
    have ht : Hᵀ = H := by simpa using hH.isHermitian.eq
    rw [dotProduct_mulVec, ← mulVec_transpose, ht, dotProduct_comm]
  set q := H⁻¹ *ᵥ r with hq
  have hHq : H *ᵥ q = r := by rw [hq, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec]
  have quad0 : ∀ x : m → ℝ, 0 ≤ x ⬝ᵥ (H *ᵥ x) := fun x => by simpa using hH.posSemidef.dotProduct_mulVec_nonneg x
  have e1 : r ⬝ᵥ q = q ⬝ᵥ (H *ᵥ q) := by rw [hHq, dotProduct_comm]
  have e2 : r ⬝ᵥ h = q ⬝ᵥ (H *ᵥ h) := by rw [sym, hHq, dotProduct_comm]
  have hq2 : ∀ t : ℝ, 0 ≤ (r ⬝ᵥ q) * (t * t) + 2 * (r ⬝ᵥ h) * t + h ⬝ᵥ (H *ᵥ h) := fun t => by
    have := quad0 (t • q + h)
    simp only [mulVec_add, mulVec_smul, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul] at this
    rw [sym h q, ← e1, ← e2] at this
    linarith
  have disc := discrim_le_zero hq2
  have a0 : 0 ≤ r ⬝ᵥ q := e1 ▸ quad0 q
  rw [← sqrt_mul a0]
  refine abs_le_sqrt ?_
  rw [discrim] at disc; linarith

/-- What the look needs: along every line from `θ` with `|h| = 1`, up to the length `T`, `b` stays above 0 and the second slope is at least `e^(-Λ t)`. -/
def Fall.Slow (S : Fall m) (θ : m → ℝ) (Λ T : ℝ) : Prop :=
  ∀ h, S.len θ h = 1 → ∀ t ∈ Icc 0 T, θ + t • h ∈ S.Dom ∧ exp (-(Λ * t)) ≤ h ⬝ᵥ (S.H (θ + t • h) *ᵥ h)

/-- How `G` and its slope go up from `θ`, at the least. -/
lemma Fall.Smooth.grows (hS : S.Smooth) (hθ : θ ∈ S.Dom) {Λ T : ℝ} (L0 : 0 < Λ) (hs : ∀ t ∈ Icc 0 T, θ + t • h ∈ S.Dom ∧ exp (-(Λ * t)) ≤ h ⬝ᵥ (S.H (θ + t • h) *ᵥ h)) (h1 : S.len θ h = 1) {t : ℝ} (ht : t ∈ Icc 0 T) :
    -S.dec θ + (1 - exp (-(Λ * t))) / Λ ≤ S.g (θ + t • h) ⬝ᵥ h ∧ S.G θ - S.dec θ * t + (exp (-(Λ * t)) - 1 + Λ * t) / Λ ^ 2 ≤ S.G (θ + t • h) := by
  set l := S.dec θ with hl
  have mem : ∀ t ∈ Icc (0 : ℝ) T, θ + t • h ∈ S.Dom := fun t ht => (hs t ht).1
  have z0 : (0 : ℝ) ∈ Icc (0 : ℝ) T := ⟨le_rfl, ht.1.trans ht.2⟩
  have dexp : ∀ t : ℝ, HasDerivAt (fun t : ℝ => exp (-(Λ * t))) (-(Λ * exp (-(Λ * t)))) t := fun t => by
    refine (((hasDerivAt_id t).const_mul Λ).neg.exp).congr_deriv ?_
    simp only [id, mul_one, Pi.neg_apply]; ring
  have d1 : ∀ t ∈ Icc (0 : ℝ) T, HasDerivAt (fun t : ℝ => S.g (θ + t • h) ⬝ᵥ h - (1 - exp (-(Λ * t))) / Λ) (h ⬝ᵥ (S.H (θ + t • h) *ᵥ h) - exp (-(Λ * t))) t := fun t ht => by
    refine ((hS.line2 (mem t ht) h).sub (((dexp t).const_sub 1).div_const Λ)).congr_deriv ?_
    field_simp
  have m1 : MonotoneOn (fun t : ℝ => S.g (θ + t • h) ⬝ᵥ h - (1 - exp (-(Λ * t))) / Λ) (Icc 0 T) :=
    monotoneOn_of_deriv_nonneg (convex_Icc 0 T) (fun t ht => (d1 t ht).continuousAt.continuousWithinAt) (fun t ht => (d1 t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => by
      have ht := interior_subset ht
      rw [(d1 t ht).deriv]; linarith [(hs t ht).2]
  have s0 : -l ≤ S.g θ ⬝ᵥ h := by
    have := (abs_le.1 (S.dot_le_reach (hS.pos θ hθ) (S.g θ) h)).1
    rw [h1, mul_one] at this; exact this
  have low : ∀ t ∈ Icc (0 : ℝ) T, -l + (1 - exp (-(Λ * t))) / Λ ≤ S.g (θ + t • h) ⬝ᵥ h := fun t ht => by
    have := m1 z0 ht ht.1
    simp only [zero_smul, add_zero, mul_zero, neg_zero, exp_zero, sub_self, zero_div, sub_zero] at this
    linarith
  have d2 : ∀ t ∈ Icc (0 : ℝ) T, HasDerivAt (fun t : ℝ => S.G (θ + t • h) + l * t - (exp (-(Λ * t)) - 1 + Λ * t) / Λ ^ 2)
      (S.g (θ + t • h) ⬝ᵥ h + l - (1 - exp (-(Λ * t))) / Λ) t := fun t ht => by
    have b := (((dexp t).sub_const 1).add ((hasDerivAt_id t).const_mul Λ)).div_const (Λ ^ 2)
    refine (((hS.line1 (mem t ht)).add ((hasDerivAt_id t).const_mul l)).sub b).congr_deriv ?_
    field_simp; ring
  have m2 : MonotoneOn (fun t : ℝ => S.G (θ + t • h) + l * t - (exp (-(Λ * t)) - 1 + Λ * t) / Λ ^ 2) (Icc 0 T) :=
    monotoneOn_of_deriv_nonneg (convex_Icc 0 T) (fun t ht => (d2 t ht).continuousAt.continuousWithinAt) (fun t ht => (d2 t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => by
      have ht := interior_subset ht
      rw [(d2 t ht).deriv]; linarith [low t ht]
  refine ⟨low t ht, ?_⟩
  have := m2 z0 ht ht.1
  simp only [zero_smul, add_zero, mul_zero, neg_zero, exp_zero, sub_self, zero_div, sub_zero] at this
  linarith

/-- How much lower `G` can be at a place on a line along which the second slope falls so slowly. -/
lemma Fall.Smooth.off_along (hS : S.Smooth) (hθ : θ ∈ S.Dom) {Λ T : ℝ} (L0 : 0 < Λ) (hu : S.dec θ * Λ < 1) (h1 : S.len θ h = 1) (T0 : 0 ≤ T)
    (hs : ∀ t ∈ Icc 0 T, θ + t • h ∈ S.Dom ∧ exp (-(Λ * t)) ≤ h ⬝ᵥ (S.H (θ + t • h) *ᵥ h)) : S.G θ - S.G (θ + T • h) ≤ offBy (S.dec θ * Λ) / Λ ^ 2 := by
  have := (hS.grows hθ L0 hs h1 ⟨T0, le_rfl⟩).2
  set l := S.dec θ
  set u := l * Λ with hud
  have u1 : 0 < 1 - u := by linarith
  -- the exponential is above its tangent
  have tan : (1 - u) * (1 - Λ * T - log (1 - u)) ≤ exp (-(Λ * T)) := by
    have a := add_one_le_exp (-(Λ * T) - log (1 - u))
    rw [exp_sub, exp_log u1, le_div_iff₀ u1] at a; linarith
  have key : -offBy u / Λ ^ 2 ≤ -(l * T) + (exp (-(Λ * T)) - 1 + Λ * T) / Λ ^ 2 := by
    have e2 : -(l * T) = -(u * (Λ * T)) / Λ ^ 2 := by rw [hud]; field_simp
    rw [e2, ← add_div]
    refine div_le_div_of_nonneg_right ?_ (sq_nonneg Λ)
    rw [offBy]; nlinarith
  rw [neg_div] at key
  linarith

/-- **Theorem 3**, for any `Fall`: with `u = λ Λ ≤ 1/2` there is one lowest point, `G` is no lower there than the page says, and it is no further off. -/
theorem Fall.Smooth.fall_look (hS : S.Smooth) (hθ : θ ∈ S.Dom) {Λ : ℝ} (L0 : 0 < Λ) (hu : S.dec θ * Λ ≤ 1 / 2) (hs : S.Slow θ Λ (S.far θ Λ)) :
    ∃ θs, S.Lowest θs ∧ (∀ θ', S.Lowest θ' → θ' = θs) ∧ S.G θ - S.G θs ≤ offBy (S.dec θ * Λ) / Λ ^ 2 ∧ S.len θ (θs - θ) ≤ S.far θ Λ := by
  have hH := hS.pos θ hθ
  set l := S.dec θ with hl
  set u := l * Λ with hud
  have l0 : 0 ≤ l := S.reach_nonneg _ _
  have u0 : 0 ≤ u := mul_nonneg l0 L0.le
  have u1 : 0 < 1 - u := by linarith
  set T := S.far θ Λ with hT
  have MT : Λ * T = -log (1 - u) := by rw [hT, Fall.far, ← hl, ← hud, mul_div_cancel₀ _ L0.ne']
  have T0 : 0 ≤ T := div_nonneg (neg_nonneg.2 (log_nonpos u1.le (by linarith))) L0.le
  have eT : exp (-(Λ * T)) = 1 - u := by rw [MT, neg_neg, exp_log u1]
  have l00 : S.len θ 0 = 0 := by simp [Fall.len]
  -- every place in the ball is on such a line
  have split : ∀ h, h ≠ 0 → S.len θ ((S.len θ h)⁻¹ • h) = 1 ∧ S.len θ h • ((S.len θ h)⁻¹ • h) = h := fun h h0 => by
    have p := S.len_pos hH h0
    exact ⟨by rw [S.len_smul θ h (inv_nonneg.2 p.le), inv_mul_cancel₀ p.ne'], by rw [smul_smul, mul_inv_cancel₀ p.ne', one_smul]⟩
  have ball : ∀ h, S.len θ h ≤ T → θ + h ∈ S.Dom := fun h hh => by
    by_cases h0 : h = 0
    · rw [h0, add_zero]; exact hθ
    · obtain ⟨a, b⟩ := split h h0
      have := (hs _ a (S.len θ h) ⟨S.len_nonneg _ _, hh⟩).1
      rwa [b] at this
  let B : Set (m → ℝ) := {h | S.len θ h ≤ T}
  have cont : Continuous (S.len θ) := by
    have mv : Continuous fun h : m → ℝ => S.H θ *ᵥ h := continuous_const.matrix_mulVec continuous_id
    have dot : Continuous fun w : (m → ℝ) × (m → ℝ) => w.1 ⬝ᵥ w.2 := by unfold dotProduct; fun_prop
    exact continuous_sqrt.comp (dot.comp (continuous_id.prodMk mv))
  have hB : IsCompact B := by
    refine (isCompact_univ_pi fun i : m => isCompact_Icc (a := -(S.reach θ (Pi.single i 1) * T)) (b := S.reach θ (Pi.single i 1) * T)).of_isClosed_subset (isClosed_le cont continuous_const) fun h hh i _ => ?_
    have := (S.dot_le_reach hH (Pi.single i 1) h).trans (mul_le_mul_of_nonneg_left hh (S.reach_nonneg _ _))
    rw [single_dotProduct, one_mul] at this
    exact abs_le.1 this
  have hc : ContinuousOn (fun h => S.G (θ + h)) B := hS.cG.comp (by fun_prop) fun h hh => ball h hh
  obtain ⟨h1, hh1, hmin⟩ := hB.exists_isMinOn ⟨0, show S.len θ 0 ≤ T by rw [l00]; exact T0⟩ hc
  have low : S.Lowest (θ + h1) := by
    refine ⟨ball h1 hh1, fun y hy => ?_⟩
    set h := y - θ with hh
    have ey : y = θ + h := by rw [hh]; module
    rcases le_or_gt (S.len θ h) T with hin | hout
    · rw [ey]; exact hmin hin
    -- beyond the ball: the slope at its edge points up
    have p : 0 < S.len θ h := T0.trans_lt hout
    have h0 : h ≠ 0 := fun e => by rw [e, l00] at p; exact lt_irrefl _ p
    obtain ⟨a, b⟩ := split h h0
    set k := (S.len θ h)⁻¹ • h with hk
    have lk : S.len θ (T • k) ≤ T := by rw [S.len_smul θ k T0, a, mul_one]
    refine (hmin (show T • k ∈ B from lk)).trans ?_
    have t1 := hS.above_tangent' (ball _ lk) hy
    have up : 0 ≤ S.g (θ + T • k) ⬝ᵥ k := by
      have g := (hS.grows hθ L0 (hs _ a) a ⟨T0, le_rfl⟩).1
      rw [eT, ← hl] at g
      have e0 : -l + (1 - (1 - u)) / Λ = 0 := by rw [hud]; field_simp; ring
      rwa [e0] at g
    have e : y - (θ + T • k) = (S.len θ h - T) • k := by
      rw [sub_smul, b, ey]; module
    rw [e, dotProduct_smul, smul_eq_mul] at t1
    have := mul_nonneg (sub_nonneg.2 hout.le) up
    show S.G (θ + T • k) ≤ S.G y
    linarith
  refine ⟨θ + h1, low, fun θ' h' => hS.one_lowest h' low, ?_, by rw [add_sub_cancel_left]; exact hh1⟩
  by_cases h0 : h1 = 0
  · rw [h0, add_zero, sub_self]
    refine div_nonneg ?_ (sq_nonneg _)
    have := add_one_le_exp (-(log (1 - u)))
    rw [Real.exp_neg, exp_log u1] at this
    have h2 := mul_le_mul_of_nonneg_left this u1.le
    rw [mul_inv_cancel₀ u1.ne'] at h2
    rw [offBy]; linarith
  obtain ⟨a, b⟩ := split h1 h0
  have := hS.off_along hθ L0 (by rw [← hl, ← hud]; linarith) a (S.len_nonneg θ h1) fun t ht => hs _ a t ⟨ht.1, ht.2.trans hh1⟩
  rwa [b] at this

end Surpyval.NormalDirectSteps

#print axioms Surpyval.NormalDirectSteps.Fall.Smooth.fall_look
