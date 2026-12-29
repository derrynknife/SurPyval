import Mathlib

/-!
# Bounds of a model with an offset: where the bound is, and two floors (`docs/proofs/offset_bounds.rst`, Proposition 1, Theorems 1 and 2)

Nothing here is about a law. `L` is minus the log-likelihood on the members `X` of a family, `off` a member's offset, `ψ` the quantity.
-/

open Set Filter Topology

namespace Surpyval.OffsetBoundsFloors

/-! ## Proposition 1 -/

section Piece

variable {X : Type*} [TopologicalSpace X] {L off ψ : X → ℝ} {l γ₁ γ₂ v : ℝ} {best end' : X}

/-- `C` of the page: the piece of `R = {L ≤ l}` that holds the fit. -/
noncomputable def piece (L : X → ℝ) (l : ℝ) (best : X) : Set X := connectedComponentIn {x | L x ≤ l} best

/-- `ψ(C)` "is an interval". -/
theorem piece_interval (hψ : ContinuousOn ψ (piece L l best)) : (ψ '' piece L l best).OrdConnected :=
  (isPreconnected_connectedComponentIn.image ψ hψ).ordConnected

/-- What is connected, holds a point where `f < v` and none where `f = v` is all below `v`. -/
lemma below_of_never {C : Set X} (hC : IsPreconnected C) {f : X → ℝ} (hf : ContinuousOn f C) (hb : best ∈ C) (h0 : f best < v)
    (hv : ∀ x ∈ C, f x ≠ v) : ∀ x ∈ C, f x < v := fun x hx => by
  by_contra h
  obtain ⟨y, hy, e⟩ := hC.intermediate_value hb hx hf ⟨h0.le, not_lt.1 h⟩
  exact hv y hy e

/-- **Proposition 1** of offset_bounds.rst: no member of `C` has an offset outside `(γ₁, γ₂)`, on `C` the quantity is below `v`, and the end of the path is in `C`: the
bound, the least upper bound of `ψ` on `C`, is between `ψ θ_*` and `v`. -/
theorem offset_bound_between (hoff : Continuous off) (hψ : ContinuousOn ψ {x | γ₁ < off x ∧ off x < γ₂}) (hb : L best ≤ l)
    (hb1 : γ₁ < off best) (hb2 : off best < γ₂) (h0 : ψ best < v) (h1 : ∀ x, off x = γ₁ ∨ off x = γ₂ → l < L x)
    (h2 : ∀ x, γ₁ < off x → off x < γ₂ → ψ x = v → l < L x) (h3 : JoinedIn {x | L x ≤ l} best end') :
    (∀ x ∈ piece L l best, (γ₁ < off x ∧ off x < γ₂) ∧ ψ x < v) ∧ end' ∈ piece L l best ∧
      ∃ b, IsLUB (ψ '' piece L l best) b ∧ ψ end' ≤ b ∧ b ≤ v := by
  have hR : ∀ x ∈ piece L l best, L x ≤ l := fun x hx => connectedComponentIn_subset _ _ hx
  have hC : IsPreconnected (piece L l best) := isPreconnected_connectedComponentIn
  have hbC : best ∈ piece L l best := mem_connectedComponentIn hb
  have a2 : ∀ x ∈ piece L l best, off x < γ₂ := below_of_never hC hoff.continuousOn hbC hb2 fun x hx e => absurd (hR x hx) (not_le.2 (h1 x (Or.inr e)))
  have a1 : ∀ x ∈ piece L l best, γ₁ < off x := fun x hx => by
    have := below_of_never hC (f := fun x => -off x) hoff.neg.continuousOn hbC (neg_lt_neg hb1)
      (fun x hx e => absurd (hR x hx) (not_le.2 (h1 x (Or.inl (neg_inj.1 e))))) x hx
    exact neg_lt_neg_iff.1 this
  have hψC : ContinuousOn ψ (piece L l best) := hψ.mono fun x hx => ⟨a1 x hx, a2 x hx⟩
  have a3 := below_of_never hC hψC hbC h0 fun x hx e => absurd (hR x hx) (not_le.2 (h2 x (a1 x hx) (a2 x hx) e))
  have he : end' ∈ piece L l best := by
    obtain ⟨p, hp⟩ := h3
    have : range p ⊆ piece L l best := by
      refine IsPreconnected.subset_connectedComponentIn (isPreconnected_range p.continuous) ⟨0, p.source⟩ ?_
      rintro _ ⟨t, rfl⟩; exact hp t
    exact this ⟨1, p.target⟩
  refine ⟨fun x hx => ⟨⟨a1 x hx, a2 x hx⟩, a3 x hx⟩, he, sSup (ψ '' piece L l best), ?_, ?_, ?_⟩
  · exact isLUB_csSup ⟨_, _, hbC, rfl⟩ ⟨v, by rintro _ ⟨x, hx, rfl⟩; exact (a3 x hx).le⟩
  · exact le_csSup ⟨v, by rintro _ ⟨x, hx, rfl⟩; exact (a3 x hx).le⟩ ⟨_, he, rfl⟩
  · exact csSup_le ⟨_, _, hbC, rfl⟩ (by rintro _ ⟨x, hx, rfl⟩; exact (a3 x hx).le)

/-- **Proposition 1** of offset_bounds.rst, "the same holds with `γ₁ = -∞` and the first condition for `γ₂` alone". -/
theorem offset_bound_between_far (hoff : Continuous off) (hψ : ContinuousOn ψ {x | off x < γ₂}) (hb : L best ≤ l) (hb2 : off best < γ₂)
    (h0 : ψ best < v) (h1 : ∀ x, off x = γ₂ → l < L x) (h2 : ∀ x, off x < γ₂ → ψ x = v → l < L x) (h3 : JoinedIn {x | L x ≤ l} best end') :
    (∀ x ∈ piece L l best, off x < γ₂ ∧ ψ x < v) ∧ end' ∈ piece L l best ∧ ∃ b, IsLUB (ψ '' piece L l best) b ∧ ψ end' ≤ b ∧ b ≤ v := by
  have hR : ∀ x ∈ piece L l best, L x ≤ l := fun x hx => connectedComponentIn_subset _ _ hx
  have hC : IsPreconnected (piece L l best) := isPreconnected_connectedComponentIn
  have hbC : best ∈ piece L l best := mem_connectedComponentIn hb
  have a2 : ∀ x ∈ piece L l best, off x < γ₂ := below_of_never hC hoff.continuousOn hbC hb2 fun x hx e => absurd (hR x hx) (not_le.2 (h1 x e))
  have a3 := below_of_never hC (hψ.mono a2) hbC h0 fun x hx e => absurd (hR x hx) (not_le.2 (h2 x (a2 x hx) e))
  have he : end' ∈ piece L l best := by
    obtain ⟨p, hp⟩ := h3
    have : range p ⊆ piece L l best := by
      refine IsPreconnected.subset_connectedComponentIn (isPreconnected_range p.continuous) ⟨0, p.source⟩ ?_
      rintro _ ⟨t, rfl⟩; exact hp t
    exact this ⟨1, p.target⟩
  refine ⟨fun x hx => ⟨a2 x hx, a3 x hx⟩, he, sSup (ψ '' piece L l best), ?_, ?_, ?_⟩
  · exact isLUB_csSup ⟨_, _, hbC, rfl⟩ ⟨v, by rintro _ ⟨x, hx, rfl⟩; exact (a3 x hx).le⟩
  · exact le_csSup ⟨v, by rintro _ ⟨x, hx, rfl⟩; exact (a3 x hx).le⟩ ⟨_, he, rfl⟩
  · exact csSup_le ⟨_, _, hbC, rfl⟩ (by rintro _ ⟨x, hx, rfl⟩; exact (a3 x hx).le)

/-- After **Proposition 1** of offset_bounds.rst: "if `ψ` is the offset itself, 2 is what 1 says of `v`, and the other side is not needed". -/
theorem offset_bound_offset (hoff : Continuous off) (hb : L best ≤ l) (h0 : off best < v) (h1 : ∀ x, off x = v → l < L x) :
    ∀ x ∈ piece L l best, off x < v :=
  below_of_never isPreconnected_connectedComponentIn hoff.continuousOn (mem_connectedComponentIn hb) h0
    fun x hx e => absurd (connectedComponentIn_subset _ _ hx) (not_le.2 (h1 x e))

end Piece

/-! ## One number: a slope of the slope that is above `μ` -/

/-- With a second slope of at least `μ` from 0 to `ρ` a function is above its tangent at 0 and `μ t ^ 2 / 2`. -/
lemma above_parabola {φ φ' φ'' : ℝ → ℝ} {ρ μ : ℝ} (h1 : ∀ t ∈ Icc 0 ρ, HasDerivAt φ (φ' t) t) (h2 : ∀ t ∈ Icc 0 ρ, HasDerivAt φ' (φ'' t) t)
    (h3 : ∀ t ∈ Icc 0 ρ, μ ≤ φ'' t) {t : ℝ} (ht : t ∈ Icc 0 ρ) : φ' 0 + μ * t ≤ φ' t ∧ φ 0 + φ' 0 * t + μ * t ^ 2 / 2 ≤ φ t := by
  have h0 : (0 : ℝ) ∈ Icc 0 ρ := ⟨le_rfl, ht.1.trans ht.2⟩
  have up : ∀ t ∈ Icc 0 ρ, φ' 0 + μ * t ≤ φ' t := fun t ht => by
    have m : MonotoneOn (fun t => φ' t - μ * t) (Icc 0 ρ) := by
      refine monotoneOn_of_hasDerivWithinAt_nonneg (f' := fun t => φ'' t - μ) (convex_Icc 0 ρ) (fun t ht => ?_) (fun t ht => ?_) fun t ht => ?_
      · exact ((h2 t ht).continuousAt.sub (by fun_prop)).continuousWithinAt
      · exact (((h2 t (interior_subset ht)).sub ((hasDerivAt_id t).const_mul μ)).congr_deriv (by simp)).hasDerivWithinAt
      · exact sub_nonneg.2 (h3 t (interior_subset ht))
    have := m h0 ht ht.1
    simp only [mul_zero, sub_zero] at this; linarith
  refine ⟨up t ht, ?_⟩
  have m : MonotoneOn (fun t => φ t - φ' 0 * t - μ * t ^ 2 / 2) (Icc 0 ρ) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (f' := fun t => φ' t - φ' 0 - μ * t) (convex_Icc 0 ρ) (fun t ht => ?_) (fun t ht => ?_) fun t ht => ?_
    · exact (((h1 t ht).continuousAt.sub (by fun_prop)).sub (by fun_prop)).continuousWithinAt
    · have d1 : HasDerivAt (fun t : ℝ => φ' 0 * t) (φ' 0) t := by simpa using (hasDerivAt_id t).const_mul (φ' 0)
      have d2 : HasDerivAt (fun t : ℝ => μ * t ^ 2 / 2) (μ * t) t := (((hasDerivAt_pow 2 t).const_mul μ).div_const 2).congr_deriv (by simp; ring)
      exact (((h1 t (interior_subset ht)).sub d1).sub d2).hasDerivWithinAt
    · have := up t (interior_subset ht); linarith
  have := m h0 ht ht.1
  simp only [mul_zero, sub_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div] at this
  linarith

/-- `- G t + μ t ^ 2 / 2` is at least `- G ^ 2 / (2 μ)`. -/
lemma parabola_low {G μ t : ℝ} (hμ : 0 < μ) : -(G ^ 2 / (2 * μ)) ≤ -(G * t) + μ * t ^ 2 / 2 := by
  have : -(G * t) + μ * t ^ 2 / 2 + G ^ 2 / (2 * μ) = (μ * t - G) ^ 2 / (2 * μ) := by field_simp; ring
  have h2 : 0 ≤ (μ * t - G) ^ 2 / (2 * μ) := by positivity
  linarith

/-! ## Theorem 1 -/

/-- **Theorem 1** of offset_bounds.rst (in any number of dimensions): `f` convex on a convex set, twice differentiable on the disc of radius `r` about `y₀` with no second slope
below `μ` there, and a slope `g` at `y₀` with `|g| < μ r / 2`: `f` is nowhere on the set below `f y₀ - |g|² / (2 μ)`. -/
theorem floor_at_offset {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {f : E → ℝ} {D : Set E} (hf : ConvexOn ℝ D f) {y₀ : E} {r μ : ℝ}
    (hr : 0 < r) (hμ : 0 < μ) (hsub : Metric.ball y₀ r ⊆ D) {G : E → E →L[ℝ] ℝ} {H : E → E →L[ℝ] E →L[ℝ] ℝ}
    (h1 : ∀ y ∈ Metric.ball y₀ r, HasFDerivAt f (G y) y) (h2 : ∀ y ∈ Metric.ball y₀ r, HasFDerivAt G (H y) y)
    (h3 : ∀ y ∈ Metric.ball y₀ r, ∀ v, μ * ‖v‖ ^ 2 ≤ H y v v) (hg : ‖G y₀‖ < μ * r / 2) {y : E} (hy : y ∈ D) :
    f y₀ - ‖G y₀‖ ^ 2 / (2 * μ) ≤ f y := by
  have hyD : y₀ ∈ D := hsub (Metric.mem_ball_self hr)
  -- inside the disc, along the line from `y₀`
  have inside : ∀ v : E, ‖v‖ = 1 → ∀ ρ, 0 ≤ ρ → ρ < r → f y₀ - ‖G y₀‖ * ρ + μ * ρ ^ 2 / 2 ≤ f (y₀ + ρ • v) := fun v hv ρ hρ0 hρ => by
    have mem : ∀ t ∈ Icc 0 ρ, y₀ + t • v ∈ Metric.ball y₀ r := fun t ht => by
      rw [Metric.mem_ball, dist_eq_norm, add_sub_cancel_left, norm_smul, hv, mul_one, Real.norm_of_nonneg ht.1]; exact ht.2.trans_lt hρ
    have line : ∀ t : ℝ, HasDerivAt (fun t : ℝ => y₀ + t • v) v t := fun t => by
      simpa using ((hasDerivAt_id t).smul_const v).const_add y₀
    have d1 : ∀ t ∈ Icc 0 ρ, HasDerivAt (fun t : ℝ => f (y₀ + t • v)) (G (y₀ + t • v) v) t := fun t ht => (h1 _ (mem t ht)).comp_hasDerivAt t (line t)
    have d2 : ∀ t ∈ Icc 0 ρ, HasDerivAt (fun t : ℝ => G (y₀ + t • v) v) (H (y₀ + t • v) v v) t := fun t ht => by
      have := ((h2 _ (mem t ht)).comp_hasDerivAt t (line t))
      simpa using this.clm_apply (hasDerivAt_const t v)
    have key := (above_parabola d1 d2 (fun t ht => by have := h3 _ (mem t ht) v; rwa [hv, one_pow, mul_one] at this) (t := ρ) ⟨hρ0, le_rfl⟩).2
    simp only [zero_smul, add_zero] at key
    have h4 : -(‖G y₀‖) ≤ G y₀ v := by
      have := (G y₀).le_opNorm v
      rw [hv, mul_one, Real.norm_eq_abs] at this
      exact (abs_le.1 this).1
    nlinarith
  by_cases hyr : dist y y₀ < r
  · rcases eq_or_ne y y₀ with rfl | hne
    · have : 0 ≤ ‖G y‖ ^ 2 / (2 * μ) := by positivity
      linarith
    · have hn : ‖y - y₀‖ ≠ 0 := norm_ne_zero_iff.2 (sub_ne_zero.2 hne)
      have := inside ((‖y - y₀‖)⁻¹ • (y - y₀)) (by rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hn]) ‖y - y₀‖ (norm_nonneg _)
        (by rwa [← dist_eq_norm])
      rw [smul_smul, mul_inv_cancel₀ hn, one_smul, add_sub_cancel] at this
      have := parabola_low (G := ‖G y₀‖) (t := ‖y - y₀‖) hμ
      linarith
  · -- outside: a circle inside the disc on which `f` is above `f y₀`
    obtain ⟨ρ, h4, h5⟩ : ∃ ρ, 2 * ‖G y₀‖ / μ < ρ ∧ ρ < r := exists_between (by rw [div_lt_iff₀ hμ]; linarith)
    have hρ0 : 0 < ρ := lt_of_le_of_lt (by positivity) h4
    have hd : r ≤ ‖y - y₀‖ := by rw [← dist_eq_norm]; exact not_lt.1 hyr
    have hn : 0 < ‖y - y₀‖ := hr.trans_le hd
    have c := inside ((‖y - y₀‖)⁻¹ • (y - y₀)) (by rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hn.ne']) ρ hρ0.le h5
    have up : f y₀ < f (y₀ + ρ • (‖y - y₀‖)⁻¹ • (y - y₀)) := by
      refine lt_of_lt_of_le ?_ c
      rw [div_lt_iff₀ hμ] at h4
      nlinarith
    set θ := ρ * (‖y - y₀‖)⁻¹
    have hθ0 : 0 < θ := by positivity
    have hθ1 : θ ≤ 1 := by simp only [θ]; rw [← div_eq_mul_inv, div_le_one hn]; exact h5.le.trans hd
    have e : y₀ + ρ • (‖y - y₀‖)⁻¹ • (y - y₀) = (1 - θ) • y₀ + θ • y := by rw [smul_smul]; simp only [θ]; module
    have cv := hf.2 hyD hy (sub_nonneg.2 hθ1) hθ0.le (by ring)
    rw [← e, smul_eq_mul, smul_eq_mul] at cv
    have : f y₀ < f y := by
      by_contra hcon
      have := mul_le_mul_of_nonneg_left (not_lt.1 hcon) hθ0.le
      linarith
    have h6 : 0 ≤ ‖G y₀‖ ^ 2 / (2 * μ) := by positivity
    linarith

/-- After **Theorem 1** of offset_bounds.rst: for a matrix with `h₁₁, h₂₂ ≥ λ` and `|h₁₂| ≤ ε` no second slope is below `λ - ε`. -/
theorem matrix_floor {h11 h12 h22 lam ε : ℝ} (h1 : lam ≤ h11) (h2 : lam ≤ h22) (h3 : |h12| ≤ ε) (u w : ℝ) :
    (lam - ε) * (u ^ 2 + w ^ 2) ≤ h11 * u ^ 2 + 2 * h12 * (u * w) + h22 * w ^ 2 := by
  have h4 : |2 * (u * w)| ≤ u ^ 2 + w ^ 2 := abs_le.2 ⟨by nlinarith [sq_nonneg (u + w)], by nlinarith [sq_nonneg (u - w)]⟩
  have h5 : |h12 * (2 * (u * w))| ≤ ε * (u ^ 2 + w ^ 2) := by
    rw [abs_mul]; exact mul_le_mul h3 h4 (abs_nonneg _) ((abs_nonneg _).trans h3)
  have := (abs_le.1 h5).1
  nlinarith [mul_le_mul_of_nonneg_right h1 (sq_nonneg u), mul_le_mul_of_nonneg_right h2 (sq_nonneg w)]

/-! ## Theorem 2 -/

/-- **Theorem 2** of offset_bounds.rst. `F δ ξ` is `f (s₀ + δ) (x₀ + T δ + ξ)`. On the cell `|δ| ≤ η`, for `|ξ| ≤ r`: `F` has the slope `Fx` in `ξ`, that has the slope `Fxx ≥ μ > 0`; along
`ξ = 0`, `Fx` has the slope `Fsx` in `δ`, at most `κ` in size, and `F` the slope `Fs`, that has the slope `Fss ≥ β`. With `G = |Fx 0 0| + κ η < μ r`, and `m` no less than
`-Fs 0 δ - β δ² / 2` on the cell, `f` is nowhere over the cell below `f s₀ x₀ - G² / (2 μ) - m`. -/
theorem floor_on_cell {f : ℝ → ℝ → ℝ} {X : Set ℝ} {s₀ x₀ T η r μ κ β m : ℝ} (hη : 0 ≤ η) (hr : 0 < r) (hμ : 0 < μ) (hκ : 0 ≤ κ)
    (conv : ∀ s, |s - s₀| ≤ η → ConvexOn ℝ X (f s)) (inX : ∀ x, |x - x₀| ≤ |T| * η + r → x ∈ X) {Fx Fxx : ℝ → ℝ → ℝ} {Fsx Fs Fss : ℝ → ℝ}
    (d1 : ∀ δ ξ, |δ| ≤ η → |ξ| ≤ r → HasDerivAt (fun ξ => f (s₀ + δ) (x₀ + T * δ + ξ)) (Fx δ ξ) ξ)
    (d2 : ∀ δ ξ, |δ| ≤ η → |ξ| ≤ r → HasDerivAt (Fx δ) (Fxx δ ξ) ξ) (h2 : ∀ δ ξ, |δ| ≤ η → |ξ| ≤ r → μ ≤ Fxx δ ξ)
    (d3 : ∀ δ, |δ| ≤ η → HasDerivAt (fun δ => Fx δ 0) (Fsx δ) δ) (h3 : ∀ δ, |δ| ≤ η → |Fsx δ| ≤ κ)
    (d4 : ∀ δ, |δ| ≤ η → HasDerivAt (fun δ => f (s₀ + δ) (x₀ + T * δ)) (Fs δ) δ) (d5 : ∀ δ, |δ| ≤ η → HasDerivAt Fs (Fss δ) δ)
    (h5 : ∀ δ, |δ| ≤ η → β ≤ Fss δ) (hG : |Fx 0 0| + κ * η < μ * r) (hm : ∀ δ, |δ| ≤ η → -(Fs 0) * δ - β * δ ^ 2 / 2 ≤ m) {s x : ℝ}
    (hs : |s - s₀| ≤ η) (hx : x ∈ X) : f s₀ x₀ - (|Fx 0 0| + κ * η) ^ 2 / (2 * μ) - m ≤ f s x := by
  set G := |Fx 0 0| + κ * η
  have hG0 : 0 ≤ G := by positivity
  set δ := s - s₀
  have es : s = s₀ + δ := by simp only [δ]; ring
  have h00 : |(0 : ℝ)| ≤ η := by simpa using hη
  have hr0 : |(0 : ℝ)| ≤ r := by simpa using hr.le
  -- the slope in `x` on the line `ξ = 0`
  have slope0 : |Fx δ 0| ≤ G := by
    have c : Convex ℝ {δ : ℝ | |δ| ≤ η} := by
      have : {δ : ℝ | |δ| ≤ η} = Icc (-η) η := Set.ext fun x => abs_le (a := x) (b := η)
      rw [this]; exact convex_Icc _ _
    have := c.norm_image_sub_le_of_norm_hasDerivWithin_le (fun δ hδ => (d3 δ hδ).hasDerivWithinAt) (fun δ hδ => by rw [Real.norm_eq_abs]; exact h3 δ hδ)
      (show (0 : ℝ) ∈ {δ : ℝ | |δ| ≤ η} from h00) (show δ ∈ {δ : ℝ | |δ| ≤ η} from hs)
    rw [Real.norm_eq_abs, Real.norm_eq_abs, sub_zero] at this
    have h6 : κ * |δ| ≤ κ * η := mul_le_mul_of_nonneg_left hs hκ
    have h7 := abs_sub_abs_le_abs_sub (Fx δ 0) (Fx 0 0)
    simp only [G]; linarith
  -- along `ξ = 0`
  have along : f s₀ x₀ - m ≤ f (s₀ + δ) (x₀ + T * δ) := by
    have h8 := hm δ hs
    rcases le_total 0 δ with hδ | hδ
    · have key := (above_parabola (ρ := δ) (fun t ht => d4 t (by rw [abs_of_nonneg ht.1]; exact ht.2.trans ((le_abs_self δ).trans hs)))
        (fun t ht => d5 t (by rw [abs_of_nonneg ht.1]; exact ht.2.trans ((le_abs_self δ).trans hs)))
        (fun t ht => h5 t (by rw [abs_of_nonneg ht.1]; exact ht.2.trans ((le_abs_self δ).trans hs))) ⟨hδ, le_rfl⟩).2
      simp only [mul_zero, add_zero] at key; linarith
    · have hb : ∀ t ∈ Icc 0 (-δ), |(-t)| ≤ η := fun t ht => by
        rw [abs_neg, abs_of_nonneg ht.1]; exact ht.2.trans ((neg_le_abs δ).trans hs)
      have key := (above_parabola (ρ := -δ) (φ := fun t => f (s₀ + -t) (x₀ + T * -t)) (φ' := fun t => -Fs (-t)) (φ'' := fun t => Fss (-t))
        (fun t ht => ((d4 (-t) (hb t ht)).comp t (hasDerivAt_neg t)).congr_deriv (by ring))
        (fun t ht => ((d5 (-t) (hb t ht)).comp t (hasDerivAt_neg t)).neg.congr_deriv (by ring))
        (fun t ht => h5 (-t) (hb t ht)) ⟨by linarith, le_rfl⟩).2
      simp only [neg_zero, mul_zero, add_zero, neg_neg] at key
      have : (-δ) ^ 2 = δ ^ 2 := by ring
      rw [this] at key; linarith
  -- in `ξ`, within `r`
  set F := fun ξ => f (s₀ + δ) (x₀ + T * δ + ξ)
  have F0 : F 0 = f (s₀ + δ) (x₀ + T * δ) := by simp [F]
  have right : ∀ ξ ∈ Icc 0 r, Fx δ 0 + μ * ξ ≤ Fx δ ξ ∧ F 0 + Fx δ 0 * ξ + μ * ξ ^ 2 / 2 ≤ F ξ := fun ξ hξ =>
    above_parabola (ρ := r) (φ := F) (fun t ht => d1 δ t hs (by rw [abs_of_nonneg ht.1]; exact ht.2))
      (fun t ht => d2 δ t hs (by rw [abs_of_nonneg ht.1]; exact ht.2)) (fun t ht => h2 δ t hs (by rw [abs_of_nonneg ht.1]; exact ht.2)) hξ
  have left : ∀ ξ ∈ Icc 0 r, -Fx δ 0 + μ * ξ ≤ -Fx δ (-ξ) ∧ F 0 + -Fx δ 0 * ξ + μ * ξ ^ 2 / 2 ≤ F (-ξ) := fun ξ hξ => by
    have hb : ∀ t ∈ Icc 0 r, |(-t)| ≤ r := fun t ht => by rw [abs_neg, abs_of_nonneg ht.1]; exact ht.2
    have := above_parabola (ρ := r) (φ := fun t => F (-t)) (φ' := fun t => -Fx δ (-t)) (φ'' := fun t => Fxx δ (-t))
      (fun t ht => ((d1 δ (-t) hs (hb t ht)).comp t (hasDerivAt_neg t)).congr_deriv (by ring))
      (fun t ht => ((d2 δ (-t) hs (hb t ht)).comp t (hasDerivAt_neg t)).neg.congr_deriv (by ring))
      (fun t ht => h2 δ (-t) hs (hb t ht)) hξ
    simpa using this
  have sl := abs_le.1 slope0
  have within : ∀ ξ, |ξ| ≤ r → F 0 - G ^ 2 / (2 * μ) ≤ F ξ := fun ξ hξ => by
    rcases le_total 0 ξ with h | h
    · have h9 := (right ξ ⟨h, (le_abs_self ξ).trans hξ⟩).2
      have := parabola_low (G := G) (t := ξ) hμ
      nlinarith
    · have h9 := (left (-ξ) ⟨by linarith, (neg_le_abs ξ).trans hξ⟩).2
      rw [neg_neg] at h9
      have := parabola_low (G := G) (t := -ξ) hμ
      nlinarith
  have cF : ConvexOn ℝ X (f (s₀ + δ)) := by rw [← es]; exact conv s hs
  have near : ∀ ξ, |ξ| ≤ r → x₀ + T * δ + ξ ∈ X := fun ξ hξ => inX _ (by
    have h9 : |T * δ| ≤ |T| * η := by rw [abs_mul]; exact mul_le_mul_of_nonneg_left hs (abs_nonneg T)
    calc |x₀ + T * δ + ξ - x₀| = |T * δ + ξ| := by congr 1; ring
      _ ≤ |T * δ| + |ξ| := abs_add_le _ _
      _ ≤ _ := add_le_add h9 hξ)
  -- and further out `F` is higher than at `± r`
  have all : F 0 - G ^ 2 / (2 * μ) ≤ f (s₀ + δ) x := by
    set ξ := x - (x₀ + T * δ)
    have ex : x = x₀ + T * δ + ξ := by simp only [ξ]; ring
    by_cases hξ : |ξ| ≤ r
    · rw [ex]; exact within ξ hξ
    · have tangent : ∀ ζ, |ζ| = r → F ζ + Fx δ ζ * (ξ - ζ) ≤ f (s₀ + δ) x := fun ζ hζ => by
        have hz := near ζ hζ.le
        have line : HasDerivAt (fun t : ℝ => x₀ + T * δ + (ζ + t * (ξ - ζ))) (ξ - ζ) 0 := by
          simpa using (((hasDerivAt_id (0 : ℝ)).mul_const (ξ - ζ)).const_add ζ).const_add (x₀ + T * δ)
        have line2 : HasDerivAt (fun t : ℝ => ζ + t * (ξ - ζ)) (ξ - ζ) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (ξ - ζ)).const_add ζ
        have d : HasDerivAt (fun t : ℝ => F (ζ + t * (ξ - ζ))) (Fx δ ζ * (ξ - ζ)) 0 := by
          have h9 : HasDerivAt F (Fx δ ζ) (ζ + 0 * (ξ - ζ)) := by simpa using d1 δ ζ hs hζ.le
          exact HasDerivAt.comp (h₂ := F) (h := fun t : ℝ => ζ + t * (ξ - ζ)) 0 h9 line2
        have slope : Tendsto (fun t : ℝ => t⁻¹ * (F (ζ + t * (ξ - ζ)) - F ζ)) (𝓝[>] 0) (𝓝 (Fx δ ζ * (ξ - ζ))) := by
          have := (hasDerivAt_iff_tendsto_slope_zero.1 d).mono_left (nhdsGT_le_nhdsNE 0)
          simpa using this
        have hev : ∀ᶠ t : ℝ in 𝓝[>] 0, t⁻¹ * (F (ζ + t * (ξ - ζ)) - F ζ) ≤ f (s₀ + δ) x - F ζ := by
          filter_upwards [Ioo_mem_nhdsGT (zero_lt_one' ℝ)] with t ht
          have h1 := cF.2 hz hx (by linarith [ht.2] : (0 : ℝ) ≤ 1 - t) ht.1.le (by ring)
          have e2 : (1 - t) • (x₀ + T * δ + ζ) + t • x = x₀ + T * δ + (ζ + t * (ξ - ζ)) := by
            rw [ex, smul_eq_mul, smul_eq_mul]; ring
          rw [e2, smul_eq_mul, smul_eq_mul] at h1
          rw [inv_mul_le_iff₀ ht.1]
          show f (s₀ + δ) (x₀ + T * δ + (ζ + t * (ξ - ζ))) - f (s₀ + δ) (x₀ + T * δ + ζ) ≤ _
          have : F ζ = f (s₀ + δ) (x₀ + T * δ + ζ) := rfl
          rw [this]; nlinarith
        linarith [le_of_tendsto slope hev]
      rcases le_total 0 ξ with h | h
      · have hξr : r < ξ := by rwa [abs_of_nonneg h, not_le] at hξ
        have h9 := (right r ⟨hr.le, le_rfl⟩).1
        have h10 := tangent r (abs_of_pos hr)
        have h11 := within r (abs_of_pos hr).le
        nlinarith [mul_nonneg (show 0 ≤ Fx δ r by linarith [sl.1]) (sub_nonneg.2 hξr.le)]
      · have hξr : ξ < -r := by rw [abs_of_nonpos h, not_le] at hξ; linarith
        have h9 := (left r ⟨hr.le, le_rfl⟩).1
        have h10 := tangent (-r) (by rw [abs_neg, abs_of_pos hr])
        have h11 := within (-r) (by rw [abs_neg, abs_of_pos hr])
        nlinarith [mul_nonneg (show 0 ≤ -Fx δ (-r) by linarith [sl.2]) (show 0 ≤ -r - ξ by linarith)]
  rw [es]
  rw [F0] at all
  linarith

/-- After **Theorem 2** of offset_bounds.rst: "the last term is at most `|F_δ| η + max(-β, 0) η² / 2`, and where `β > 0` at most `F_δ² / (2 β)`". -/
theorem last_term {a β η δ : ℝ} (hδ : |δ| ≤ η) : -a * δ - β * δ ^ 2 / 2 ≤ |a| * η + max (-β) 0 * η ^ 2 / 2 ∧
    (0 < β → -a * δ - β * δ ^ 2 / 2 ≤ a ^ 2 / (2 * β)) := by
  have hη : 0 ≤ η := (abs_nonneg δ).trans hδ
  constructor
  · have h1 : -a * δ ≤ |a| * η := (le_abs_self _).trans (by rw [abs_mul, abs_neg]; exact mul_le_mul_of_nonneg_left hδ (abs_nonneg a))
    have h2 : δ ^ 2 ≤ η ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg δ) hδ 2
    have h3 : -β * δ ^ 2 ≤ max (-β) 0 * η ^ 2 := mul_le_mul (le_max_left _ _) h2 (sq_nonneg δ) (le_max_right _ _)
    linarith
  · intro hβ
    have := parabola_low (G := -a) (t := δ) hβ
    have e : (-a) ^ 2 = a ^ 2 := by ring
    rw [e] at this; linarith

#print axioms offset_bound_between
#print axioms offset_bound_between_far
#print axioms offset_bound_offset
#print axioms piece_interval
#print axioms floor_at_offset
#print axioms matrix_floor
#print axioms floor_on_cell
#print axioms last_term

end Surpyval.OffsetBoundsFloors
