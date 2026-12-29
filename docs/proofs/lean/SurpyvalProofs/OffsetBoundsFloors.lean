import Mathlib

/-!
# A floor at one offset, and a floor on a cell of offsets

Theorems 1 and 2 of `docs/proofs/offset_bounds.rst`, with what the page says of their numbers.
-/

open Set Filter Topology Real
open scoped InnerProductSpace

namespace Surpyval.OffsetBoundsFloors

/-- With a second slope of at least `β` between 0 and `δ` a function is above its tangent at 0 by `β δ² / 2` or more. -/
lemma taylor_floor {F F' F'' : ℝ → ℝ} {δ β : ℝ} (h1 : ∀ t ∈ uIcc 0 δ, HasDerivAt F (F' t) t) (h2 : ∀ t ∈ uIcc 0 δ, HasDerivAt F' (F'' t) t)
    (hβ : ∀ t ∈ uIcc 0 δ, β ≤ F'' t) : F 0 + F' 0 * δ + β * δ ^ 2 / 2 ≤ F δ := by
  -- along `u` from 0 to 1
  have hm {u : ℝ} (hu : u ∈ Icc (0 : ℝ) 1) : u * δ ∈ uIcc 0 δ := by
    rcases le_total 0 δ with h | h
    · rw [uIcc_of_le h]; exact ⟨mul_nonneg hu.1 h, mul_le_of_le_one_left h hu.2⟩
    · rw [uIcc_of_ge h]; exact ⟨by nlinarith [hu.2], mul_nonpos_of_nonneg_of_nonpos hu.1 h⟩
  have d (u : ℝ) : HasDerivAt (fun u => u * δ) δ u := by simpa using (hasDerivAt_id' u).mul_const δ
  have g1 {u : ℝ} (hu : u ∈ Icc (0 : ℝ) 1) : HasDerivAt (fun u => F (u * δ)) (F' (u * δ) * δ) u := (h1 _ (hm hu)).comp u (d u)
  have g2 {u : ℝ} (hu : u ∈ Icc (0 : ℝ) 1) : HasDerivAt (fun u => F' (u * δ) * δ) (F'' (u * δ) * δ * δ) u := ((h2 _ (hm hu)).comp u (d u)).mul_const δ
  have m1 : MonotoneOn (fun u => F' (u * δ) * δ - β * δ ^ 2 * u) (Icc 0 1) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 1) (f' := fun u => F'' (u * δ) * δ * δ - β * δ ^ 2 * 1)
      (fun u hu => ((g2 hu).sub ((hasDerivAt_id' u).const_mul _)).continuousAt.continuousWithinAt)
      (fun u hu => ((g2 (interior_subset hu)).sub ((hasDerivAt_id' u).const_mul _)).hasDerivWithinAt) fun u hu => ?_
    have := mul_le_mul_of_nonneg_right (hβ _ (hm (interior_subset hu))) (sq_nonneg δ)
    linarith
  have m2 : MonotoneOn (fun u => F (u * δ) - F' 0 * δ * u - β * δ ^ 2 * (u ^ 2 / 2)) (Icc 0 1) := by
    have g3 {u : ℝ} (hu : u ∈ Icc (0 : ℝ) 1) : HasDerivAt (fun u => F (u * δ) - F' 0 * δ * u - β * δ ^ 2 * (u ^ 2 / 2)) (F' (u * δ) * δ - F' 0 * δ - β * δ ^ 2 * u) u := by
      have h3 : HasDerivAt (fun u : ℝ => u ^ 2 / 2) u u := ((hasDerivAt_pow 2 u).div_const 2).congr_deriv (by push_cast; ring)
      exact (((g1 hu).sub ((hasDerivAt_id' u).const_mul (F' 0 * δ))).sub (h3.const_mul _)).congr_deriv (by ring)
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 1) (fun u hu => (g3 hu).continuousAt.continuousWithinAt)
      (fun u hu => (g3 (interior_subset hu)).hasDerivWithinAt) fun u hu => ?_
    have hu' := interior_subset hu
    have := m1 (left_mem_Icc.mpr zero_le_one) hu' hu'.1
    simp only [zero_mul, mul_zero, sub_zero] at this
    linarith
  have := m2 (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_le_one
  simp only [zero_mul, mul_zero, sub_zero, one_mul, mul_one, one_pow, zero_pow two_ne_zero, zero_div] at this
  linarith

/-- "A path to the end": a function with the value and the slope at the middle of a cell and no second slope above `β` is at most that value plus the slope's size times
the half width, plus `max β 0` times half its square. -/
theorem cell_ceiling {F F' F'' : ℝ → ℝ} {η β : ℝ} (h1 : ∀ t ∈ Icc (-η) η, HasDerivAt F (F' t) t) (h2 : ∀ t ∈ Icc (-η) η, HasDerivAt F' (F'' t) t)
    (hβ : ∀ t ∈ Icc (-η) η, F'' t ≤ β) {δ : ℝ} (hδ : |δ| ≤ η) : F δ ≤ F 0 + |F' 0| * η + max β 0 * η ^ 2 / 2 := by
  have hη : 0 ≤ η := (abs_nonneg δ).trans hδ
  have sub : uIcc 0 δ ⊆ Icc (-η) η := by
    have := abs_le.mp hδ
    exact uIcc_subset_Icc ⟨by linarith, hη⟩ this
  have := taylor_floor (F := fun t => -F t) (F' := fun t => -F' t) (F'' := fun t => -F'' t) (δ := δ) (β := -β) (fun t ht => (h1 t (sub ht)).neg)
    (fun t ht => (h2 t (sub ht)).neg) fun t ht => neg_le_neg (hβ t (sub ht))
  have a1 : F' 0 * δ ≤ |F' 0| * η := (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left hδ (abs_nonneg _))
  have a2 : δ ^ 2 ≤ η ^ 2 := sq_le_sq' (abs_le.mp hδ).1 (abs_le.mp hδ).2
  have a3 : β * δ ^ 2 ≤ max β 0 * η ^ 2 := (mul_le_mul_of_nonneg_right (le_max_left β 0) (sq_nonneg δ)).trans (mul_le_mul_of_nonneg_left a2 (le_max_right β 0))
  linarith

/-! ## Theorem 1 -/

section
variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- **Theorem 1** of offset_bounds.rst. `f` is convex on `S` (in the plane, or any space with an inner product), with the slope `g y` and the second slopes
`q y e` in the direction `e` at the places of the disc of radius `r` about `y₀`. If no second slope is below `μ` there and `|g y₀| < μ r / 2`, `f` is at least
`f y₀ - |g y₀|² / (2 μ)` on the whole of `S`. -/
theorem floor_at_one_offset {S : Set V} {f : V → ℝ} (hf : ConvexOn ℝ S f) {y₀ : V} {r μ : ℝ} (hr : 0 < r) (hμ : 0 < μ) (hS : Metric.closedBall y₀ r ⊆ S)
    {g : V → V} {q : V → V → ℝ} (h1 : ∀ y ∈ Metric.closedBall y₀ r, ∀ e, HasDerivAt (fun t : ℝ => f (y + t • e)) ⟪g y, e⟫_ℝ 0)
    (h2 : ∀ y ∈ Metric.closedBall y₀ r, ∀ e, HasDerivAt (fun t : ℝ => ⟪g (y + t • e), e⟫_ℝ) (q y e) 0)
    (hq : ∀ y ∈ Metric.closedBall y₀ r, ∀ e, μ * ‖e‖ ^ 2 ≤ q y e) (hg : ‖g y₀‖ < μ * r / 2) :
    ∀ y ∈ S, f y₀ - ‖g y₀‖ ^ 2 / (2 * μ) ≤ f y := by
  have m0 : y₀ ∈ S := hS (Metric.mem_closedBall_self hr.le)
  -- on the disc
  have inside (e : V) (he : ‖e‖ ≤ r) : f y₀ - ‖g y₀‖ * ‖e‖ + μ * ‖e‖ ^ 2 / 2 ≤ f (y₀ + e) := by
    have hin {t : ℝ} (ht : t ∈ uIcc (0 : ℝ) 1) : y₀ + t • e ∈ Metric.closedBall y₀ r := by
      rw [uIcc_of_le zero_le_one] at ht
      rw [mem_closedBall_iff_norm, add_sub_cancel_left, norm_smul, norm_of_nonneg ht.1]
      exact (mul_le_of_le_one_left (norm_nonneg e) ht.2).trans he
    have shift (t : ℝ) {φ : V → ℝ} {c : ℝ} (h : HasDerivAt (fun u : ℝ => φ (y₀ + t • e + u • e)) c 0) : HasDerivAt (fun t : ℝ => φ (y₀ + t • e)) c t := by
      have h' : HasDerivAt (fun u : ℝ => φ (y₀ + t • e + u • e)) c (t - t) := by rwa [sub_self]
      have := HasDerivAt.comp (h₂ := fun u : ℝ => φ (y₀ + t • e + u • e)) (h := fun u : ℝ => u - t) t h' ((hasDerivAt_id' t).sub_const t)
      rw [mul_one] at this
      refine this.congr_of_eventuallyEq (Eventually.of_forall fun u => ?_)
      simp only [Function.comp]; rw [add_assoc, ← add_smul, add_sub_cancel]
    have := taylor_floor (F := fun t => f (y₀ + t • e)) (F' := fun t => ⟪g (y₀ + t • e), e⟫_ℝ) (F'' := fun t => q (y₀ + t • e) e) (δ := 1) (β := μ * ‖e‖ ^ 2)
      (fun t ht => shift t (h1 _ (hin ht) e)) (fun t ht => shift t (φ := fun y => ⟪g y, e⟫_ℝ) (h2 _ (hin ht) e)) fun t ht => hq _ (hin ht) e
    simp only [zero_smul, add_zero, one_smul, mul_one, one_pow] at this
    have c := (abs_le.mp (abs_real_inner_le_norm (g y₀) e)).1
    linarith
  have sq (x : ℝ) : -(‖g y₀‖ ^ 2 / (2 * μ)) ≤ -‖g y₀‖ * x + μ * x ^ 2 / 2 := by
    have e : -‖g y₀‖ * x + μ * x ^ 2 / 2 + ‖g y₀‖ ^ 2 / (2 * μ) = (μ * x - ‖g y₀‖) ^ 2 / (2 * μ) := by field_simp; ring
    have : 0 ≤ (μ * x - ‖g y₀‖) ^ 2 / (2 * μ) := by positivity
    linarith
  intro y hy
  by_cases hd : ‖y - y₀‖ ≤ r
  · have := inside (y - y₀) hd
    rw [add_sub_cancel] at this
    linarith [sq ‖y - y₀‖]
  · -- further out it is not below the value at `y₀`
    push Not at hd
    have hp : 0 < ‖y - y₀‖ := hr.trans hd
    have low : 0 ≤ ‖g y₀‖ ^ 2 / (2 * μ) := by positivity
    by_contra hcon
    have hlt : f y < f y₀ := by linarith
    set t := r / ‖y - y₀‖ with ht
    have t0 : 0 < t := by positivity
    have t1 : t ≤ 1 := by rw [ht, div_le_one hp]; exact hd.le
    have hn : ‖t • (y - y₀)‖ = r := by rw [norm_smul, norm_of_nonneg t0.le, ht, div_mul_cancel₀ _ hp.ne']
    have a := inside (t • (y - y₀)) hn.le
    rw [hn] at a
    have b := hf.2 m0 hy (sub_nonneg.mpr t1) t0.le (sub_add_cancel 1 t)
    have e : (1 - t) • y₀ + t • y = y₀ + t • (y - y₀) := by rw [smul_sub, sub_smul, one_smul]; abel
    rw [e, smul_eq_mul, smul_eq_mul] at b
    have c := mul_lt_mul_of_pos_left hlt t0
    have d := mul_lt_mul_of_pos_right hg hr
    nlinarith
end

/-- After Theorem 1: with `h₁₁, h₂₂ ≥ λ` and `|h₁₂| ≤ ε` no second slope is below `λ - ε`. -/
theorem second_slopes {h11 h12 h22 lam ε : ℝ} (h1 : lam ≤ h11) (h2 : lam ≤ h22) (h3 : |h12| ≤ ε) (a b : ℝ) :
    (lam - ε) * (a ^ 2 + b ^ 2) ≤ h11 * a ^ 2 + 2 * h12 * (a * b) + h22 * b ^ 2 := by
  obtain ⟨l, u⟩ := abs_le.mp h3
  have := mul_le_mul_of_nonneg_right h1 (sq_nonneg a)
  have := mul_le_mul_of_nonneg_right h2 (sq_nonneg b)
  have := mul_nonneg (show 0 ≤ ε + h12 by linarith) (sq_nonneg (a + b))
  have := mul_nonneg (show 0 ≤ ε - h12 by linarith) (sq_nonneg (a - b))
  nlinarith

/-! ## Theorem 2 -/

/-- **Theorem 2** of offset_bounds.rst. `f s` is convex on the set `X` of the free number for each `s` of the cell, `F δ ξ = f (s₀ + δ) (x₀ + T δ + ξ)`, with the slopes
`Fξ`, `Fδ`, `Fξξ`, `Fδξ`, `Fδδ` for `|δ| ≤ η`, `|ξ| ≤ r`; `M` is the largest of `-Fδ(0, 0) δ - β δ² / 2` over the cell, or any number above it. -/
theorem floor_on_cell {f : ℝ → ℝ → ℝ} {X : Set ℝ} {s₀ x₀ T η r μ κ β M : ℝ} {Fξ Fδ Fξξ Fδξ Fδδ : ℝ → ℝ → ℝ} (hη : 0 ≤ η) (hr : 0 < r) (hμ : 0 < μ)
    (hf : ∀ s, |s - s₀| ≤ η → ConvexOn ℝ X (f s)) (hX : ∀ x, |x - x₀| ≤ |T| * η + r → x ∈ X)
    (d1 : ∀ δ ξ, |δ| ≤ η → |ξ| ≤ r → HasDerivAt (fun ξ => f (s₀ + δ) (x₀ + T * δ + ξ)) (Fξ δ ξ) ξ)
    (d2 : ∀ δ ξ, |δ| ≤ η → |ξ| ≤ r → HasDerivAt (Fξ δ) (Fξξ δ ξ) ξ)
    (d3 : ∀ δ ξ, |δ| ≤ η → |ξ| ≤ r → HasDerivAt (fun δ => Fξ δ ξ) (Fδξ δ ξ) δ)
    (d4 : ∀ δ ξ, |δ| ≤ η → |ξ| ≤ r → HasDerivAt (fun δ => f (s₀ + δ) (x₀ + T * δ + ξ)) (Fδ δ ξ) δ)
    (d5 : ∀ δ ξ, |δ| ≤ η → |ξ| ≤ r → HasDerivAt (fun δ => Fδ δ ξ) (Fδδ δ ξ) δ)
    (b1 : ∀ δ ξ, |δ| ≤ η → |ξ| ≤ r → μ ≤ Fξξ δ ξ) (b2 : ∀ δ ξ, |δ| ≤ η → |ξ| ≤ r → |Fδξ δ ξ| ≤ κ) (b3 : ∀ δ ξ, |δ| ≤ η → |ξ| ≤ r → β ≤ Fδδ δ ξ)
    (hG : |Fξ 0 0| + κ * η < μ * r) (hM : ∀ δ, |δ| ≤ η → -(Fδ 0 0) * δ - 1 / 2 * β * δ ^ 2 ≤ M) :
    ∀ s, |s - s₀| ≤ η → ∀ x ∈ X, f s₀ x₀ - (|Fξ 0 0| + κ * η) ^ 2 / (2 * μ) - M ≤ f s x := by
  set G := |Fξ 0 0| + κ * η with hGdef
  have r0 : |(0 : ℝ)| ≤ r := by simpa using hr.le
  have η0 : |(0 : ℝ)| ≤ η := by simpa using hη
  have κ0 : 0 ≤ κ := (abs_nonneg _).trans (b2 0 0 η0 r0)
  have G0 : 0 ≤ G := by positivity
  intro s hs x hx
  set δ := s - s₀ with hδ
  have es : s₀ + δ = s := by rw [hδ]; ring
  have seg {t : ℝ} (ht : t ∈ uIcc 0 δ) : |t| ≤ η := by
    have := abs_le.mp hs
    exact abs_le.mpr (uIcc_subset_Icc (a₂ := -η) (b₂ := η) ⟨by linarith, hη⟩ this ht)
  -- the slope in `ξ` at `(δ, 0)`
  have slope : |Fξ δ 0| ≤ G := by
    have := (convex_uIcc 0 δ).norm_image_sub_le_of_norm_hasDerivWithin_le (𝕜 := ℝ) (f := fun δ => Fξ δ 0) (f' := fun δ => Fδξ δ 0) (C := κ)
      (fun t ht => (d3 t 0 (seg ht) r0).hasDerivWithinAt) (fun t ht => b2 t 0 (seg ht) r0) left_mem_uIcc right_mem_uIcc
    rw [norm_eq_abs, norm_eq_abs, sub_zero] at this
    have h1 : |Fξ δ 0| ≤ |Fξ 0 0| + |Fξ δ 0 - Fξ 0 0| := by
      have := abs_add_le (Fξ 0 0) (Fξ δ 0 - Fξ 0 0); rwa [add_sub_cancel] at this
    have h2 := mul_le_mul_of_nonneg_left hs κ0
    linarith
  -- in the strip
  have strip {ξ : ℝ} (hξ : |ξ| ≤ r) : f s (x₀ + T * δ) - G * |ξ| + μ * ξ ^ 2 / 2 ≤ f s (x₀ + T * δ + ξ) := by
    have seg' {t : ℝ} (ht : t ∈ uIcc 0 ξ) : |t| ≤ r := by
      have := abs_le.mp hξ
      exact abs_le.mpr (uIcc_subset_Icc (a₂ := -r) (b₂ := r) ⟨by linarith, hr.le⟩ this ht)
    have := taylor_floor (fun t ht => d1 δ t hs (seg' ht)) (fun t ht => d2 δ t hs (seg' ht)) fun t ht => b1 δ t hs (seg' ht)
    rw [es, add_zero] at this
    have c : -(G * |ξ|) ≤ Fξ δ 0 * ξ := by
      have h1 := (abs_le.mp (le_refl |Fξ δ 0 * ξ|)).1
      rw [abs_mul] at h1
      have := mul_le_mul_of_nonneg_right slope (abs_nonneg ξ)
      linarith
    linarith
  have sq (u : ℝ) : -(G ^ 2 / (2 * μ)) ≤ -(G * u) + μ * u ^ 2 / 2 := by
    have e : -(G * u) + μ * u ^ 2 / 2 + G ^ 2 / (2 * μ) = (μ * u - G) ^ 2 / (2 * μ) := by field_simp; ring
    have : 0 ≤ (μ * u - G) ^ 2 / (2 * μ) := by positivity
    linarith
  -- along the middle
  have mid : f s₀ x₀ - M ≤ f s (x₀ + T * δ) := by
    have := taylor_floor (F := fun δ => f (s₀ + δ) (x₀ + T * δ + 0)) (fun t ht => d4 t 0 (seg ht) r0) (fun t ht => d5 t 0 (seg ht) r0) fun t ht => b3 t 0 (seg ht) r0
    simp only [mul_zero, add_zero, es] at this
    linarith [hM δ hs]
  have low {ξ : ℝ} (hξ : |ξ| ≤ r) : f s (x₀ + T * δ) - G ^ 2 / (2 * μ) ≤ f s (x₀ + T * δ + ξ) := by
    have h1 := strip hξ
    have h2 := sq |ξ|
    rw [sq_abs] at h2
    linarith
  suffices h : f s (x₀ + T * δ) - G ^ 2 / (2 * μ) ≤ f s x by linarith
  set ξ := x - (x₀ + T * δ) with hξdef
  have ex : x₀ + T * δ + ξ = x := by rw [hξdef]; ring
  have inX {ζ : ℝ} (hζ : |ζ| ≤ r) : x₀ + T * δ + ζ ∈ X := hX _ (by
    have : x₀ + T * δ + ζ - x₀ = T * δ + ζ := by ring
    rw [this]
    refine (abs_add_le _ _).trans (add_le_add ?_ hζ)
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hs (abs_nonneg T))
  have at' (ζ : ℝ) (hζ : |ζ| ≤ r) : HasDerivAt (f s) (Fξ δ ζ) (x₀ + T * δ + ζ) := by
    have h := d1 δ ζ hs hζ
    rw [es] at h
    have h' : HasDerivAt (fun ξ => f s (x₀ + T * δ + ξ)) (Fξ δ ζ) (x₀ + T * δ + ζ - (x₀ + T * δ)) := by rwa [add_sub_cancel_left]
    have := HasDerivAt.comp (h₂ := fun ξ => f s (x₀ + T * δ + ξ)) (h := fun u : ℝ => u - (x₀ + T * δ)) (x₀ + T * δ + ζ) h' ((hasDerivAt_id' (x₀ + T * δ + ζ)).sub_const (x₀ + T * δ))
    rw [mul_one] at this
    exact this.congr_of_eventuallyEq (Eventually.of_forall fun y => by simp only [Function.comp, add_sub_cancel])
  have mono {a b : ℝ} (ha : -r ≤ a) (hab : a ≤ b) (hb : b ≤ r) : μ * (b - a) ≤ Fξ δ b - Fξ δ a := by
    have hin {t : ℝ} (ht : t ∈ Icc a b) : |t| ≤ r := abs_le.mpr ⟨ha.trans ht.1, ht.2.trans hb⟩
    have m : MonotoneOn (fun t => Fξ δ t - μ * t) (Icc a b) := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc a b) (f' := fun t => Fξξ δ t - μ * 1)
      (fun t ht => ((d2 δ t hs (hin ht)).sub ((hasDerivAt_id' t).const_mul μ)).continuousAt.continuousWithinAt)
      (fun t ht => ((d2 δ t hs (hin (interior_subset ht))).sub ((hasDerivAt_id' t).const_mul μ)).hasDerivWithinAt)
      fun t ht => by have := b1 δ t hs (hin (interior_subset ht)); linarith
    have := m (left_mem_Icc.mpr hab) (right_mem_Icc.mpr hab) hab
    simp only at this; linarith
  have sl := abs_le.mp slope
  rcases le_or_gt |ξ| r with hin | hout
  · have := low hin; rwa [ex] at this
  · have rr : |r| ≤ r := by rw [abs_of_pos hr]
    have rr' : |-r| ≤ r := by rw [abs_neg, abs_of_pos hr]
    rcases lt_abs.mp hout with hp | hp
    · have pos : 0 < Fξ δ r := by have := mono (a := 0) (b := r) (by linarith) hr.le le_rfl; linarith
      have := (hf s hs).le_slope_of_hasDerivAt (inX rr) hx (by linarith) (at' r rr)
      rw [slope_def_field, le_div_iff₀ (by linarith)] at this
      have h2 := low rr
      nlinarith [mul_pos pos (show 0 < x - (x₀ + T * δ + r) by linarith)]
    · have neg : Fξ δ (-r) < 0 := by have := mono (a := -r) (b := 0) le_rfl (by linarith) hr.le; linarith
      have := (hf s hs).slope_le_of_hasDerivAt hx (inX rr') (by linarith) (at' (-r) rr')
      rw [slope_def_field, div_le_iff₀ (by linarith)] at this
      have h2 := low rr'
      nlinarith [mul_pos_of_neg_of_neg neg (show x - (x₀ + T * δ + -r) < 0 by linarith)]

/-- After Theorem 2: "the last term is at most `|Fδ| η + max (-β, 0) η² / 2`, and where `β > 0` at most `Fδ² / (2 β)`". -/
theorem last_term {c β η δ : ℝ} (hδ : |δ| ≤ η) : -c * δ - 1 / 2 * β * δ ^ 2 ≤ |c| * η + max (-β) 0 * η ^ 2 / 2 ∧
    (0 < β → -c * δ - 1 / 2 * β * δ ^ 2 ≤ c ^ 2 / (2 * β)) := by
  constructor
  · have a1 : -c * δ ≤ |c| * η := (le_abs_self _).trans (by rw [abs_mul, abs_neg]; exact mul_le_mul_of_nonneg_left hδ (abs_nonneg _))
    have a2 : δ ^ 2 ≤ η ^ 2 := sq_le_sq' (abs_le.mp hδ).1 (abs_le.mp hδ).2
    have a3 : -β * δ ^ 2 ≤ max (-β) 0 * η ^ 2 := (mul_le_mul_of_nonneg_right (le_max_left _ 0) (sq_nonneg δ)).trans (mul_le_mul_of_nonneg_left a2 (le_max_right _ 0))
    linarith
  · intro hβ
    have e : c ^ 2 / (2 * β) - (-c * δ - 1 / 2 * β * δ ^ 2) = (β * δ + c) ^ 2 / (2 * β) := by field_simp; ring
    have : 0 ≤ (β * δ + c) ^ 2 / (2 * β) := by positivity
    linarith

/-! ## The slopes on a cell -/

lemma nlog_slopes {N x : ℝ} (h : N = 0 ∨ x ≠ 0) : HasDerivAt (fun x => N * log x) (N / x) x ∧ HasDerivAt (fun x => N / x) (-(N / x ^ 2)) x := by
  rcases h with rfl | h
  · simp only [zero_mul, zero_div, neg_zero]; exact ⟨hasDerivAt_const x 0, hasDerivAt_const x 0⟩
  · refine ⟨((hasDerivAt_log h).const_mul N).congr_deriv (div_eq_mul_inv N x).symm, ?_⟩
    exact ((hasDerivAt_const x N).div (hasDerivAt_id' x) h).congr_deriv (by ring)

/-- The formulas after Theorem 2. A row `i` adds `-n ℓ(z)`, `z = x g + h`, with `t` the slope of `ℓ` and `u` minus its second slope; the failures add `c` (the sum of the logs of
their ages) and `-N log x` (`N = 0` where the shape is held). Along `s = s₀ + δ`, `x = x₀ + T δ + ξ`, with `z' = T g + x g' + h'` and `z'' = 2 T g' + x g'' + h''`: the
slopes `F_ξ` and `F_δ`, then `F_ξξ`, `F_δξ` and `F_δδ` as on the page. -/
theorem slopes_on_cell {ι : Type*} [Fintype ι] {n : ι → ℝ} {l t u : ι → ℝ → ℝ} {g g' g'' h h' h'' : ι → ℝ → ℝ} {c c' c'' : ℝ → ℝ} {N s₀ x₀ T δ ξ : ℝ}
    (hl : ∀ i z, HasDerivAt (l i) (t i z) z) (ht : ∀ i z, HasDerivAt (t i) (-u i z) z)
    (hg : ∀ i, HasDerivAt (g i) (g' i (s₀ + δ)) (s₀ + δ)) (hg' : ∀ i, HasDerivAt (g' i) (g'' i (s₀ + δ)) (s₀ + δ))
    (hh : ∀ i, HasDerivAt (h i) (h' i (s₀ + δ)) (s₀ + δ)) (hh' : ∀ i, HasDerivAt (h' i) (h'' i (s₀ + δ)) (s₀ + δ))
    (hc : HasDerivAt c (c' (s₀ + δ)) (s₀ + δ)) (hc' : HasDerivAt c' (c'' (s₀ + δ)) (s₀ + δ)) (hN : N = 0 ∨ x₀ + T * δ + ξ ≠ 0) :
    let x := fun δ ξ : ℝ => x₀ + T * δ + ξ
    let z := fun i (δ ξ : ℝ) => x δ ξ * g i (s₀ + δ) + h i (s₀ + δ)
    let z' := fun i (δ ξ : ℝ) => T * g i (s₀ + δ) + x δ ξ * g' i (s₀ + δ) + h' i (s₀ + δ)
    let z'' := fun i (δ ξ : ℝ) => 2 * T * g' i (s₀ + δ) + x δ ξ * g'' i (s₀ + δ) + h'' i (s₀ + δ)
    let F := fun δ ξ => c (s₀ + δ) - N * log (x δ ξ) - ∑ i, n i * l i (z i δ ξ)
    let Fξ := fun δ ξ => -(N / x δ ξ) - ∑ i, n i * (t i (z i δ ξ) * g i (s₀ + δ))
    let Fδ := fun δ ξ => c' (s₀ + δ) - N / x δ ξ * T - ∑ i, n i * (t i (z i δ ξ) * z' i δ ξ)
    HasDerivAt (F δ) (Fξ δ ξ) ξ ∧ HasDerivAt (fun δ => F δ ξ) (Fδ δ ξ) δ ∧
      HasDerivAt (Fξ δ) (∑ i, n i * (u i (z i δ ξ) * g i (s₀ + δ) ^ 2) + N / x δ ξ ^ 2) ξ ∧
      HasDerivAt (fun δ => Fξ δ ξ) (∑ i, n i * (u i (z i δ ξ) * z' i δ ξ * g i (s₀ + δ) - t i (z i δ ξ) * g' i (s₀ + δ)) + N * T / x δ ξ ^ 2) δ ∧
      HasDerivAt (fun δ => Fδ δ ξ) (∑ i, n i * (u i (z i δ ξ) * z' i δ ξ ^ 2 - t i (z i δ ξ) * z'' i δ ξ) + N * T ^ 2 / x δ ξ ^ 2 + c'' (s₀ + δ)) δ := by
  intro x z z' z'' F Fξ Fδ
  have xξ : HasDerivAt (x δ) 1 ξ := (hasDerivAt_id' ξ).const_add _
  have xδ : HasDerivAt (fun δ => x δ ξ) T δ := (((hasDerivAt_id' δ).const_mul T).const_add x₀ |>.add_const ξ).congr_deriv (mul_one T)
  have sδ : HasDerivAt (fun δ => s₀ + δ) 1 δ := (hasDerivAt_id' δ).const_add s₀
  have up {φ : ℝ → ℝ} {a : ℝ} (h : HasDerivAt φ a (s₀ + δ)) : HasDerivAt (fun δ => φ (s₀ + δ)) a δ := (h.comp δ sδ).congr_deriv (mul_one a)
  obtain ⟨n1, n2⟩ := nlog_slopes (N := N) (x := x δ ξ) hN
  have zξ (i : ι) : HasDerivAt (z i δ) (g i (s₀ + δ)) ξ := ((xξ.mul_const _).add_const _).congr_deriv (one_mul _)
  have zδ (i : ι) : HasDerivAt (fun δ => z i δ ξ) (z' i δ ξ) δ := (xδ.mul (up (hg i))).add (up (hh i))
  have zδ' (i : ι) : HasDerivAt (fun δ => z' i δ ξ) (z'' i δ ξ) δ :=
    ((((up (hg i)).const_mul T).add (xδ.mul (up (hg' i)))).add (up (hh' i))).congr_deriv (by simp only [z'', x]; ring)
  have tξ (i : ι) := (ht i (z i δ ξ)).comp ξ (zξ i)
  have tδ (i : ι) := (ht i (z i δ ξ)).comp (h₂ := t i) (h := fun δ => z i δ ξ) δ (zδ i)
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · have := ((hasDerivAt_const ξ (c (s₀ + δ))).sub (n1.comp ξ xξ)).sub (HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => ((hl i (z i δ ξ)).comp ξ (zξ i)).const_mul (n i))
    exact this.congr_deriv (by simp only [Fξ]; ring)
  · have := ((up hc).sub (n1.comp (h := fun δ => x δ ξ) δ xδ)).sub
      (HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => ((hl i (z i δ ξ)).comp (h₂ := l i) (h := fun δ => z i δ ξ) δ (zδ i)).const_mul (n i))
    exact this
  · have := (n2.comp ξ xξ).neg.sub (HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => ((tξ i).mul_const (g i (s₀ + δ))).const_mul (n i))
    refine this.congr_deriv ?_
    have e : ∑ i, n i * (-u i (z i δ ξ) * g i (s₀ + δ) * g i (s₀ + δ)) = -∑ i, n i * (u i (z i δ ξ) * g i (s₀ + δ) ^ 2) := by
      rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [e]; ring
  · have := (n2.comp (h := fun δ => x δ ξ) δ xδ).neg.sub (HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => ((tδ i).mul (up (hg i))).const_mul (n i))
    refine this.congr_deriv ?_
    have e : ∑ i, n i * (-u i (z i δ ξ) * z' i δ ξ * g i (s₀ + δ) + t i (z i δ ξ) * g' i (s₀ + δ)) =
        -∑ i, n i * (u i (z i δ ξ) * z' i δ ξ * g i (s₀ + δ) - t i (z i δ ξ) * g' i (s₀ + δ)) := by
      rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
    simp only [Function.comp] at e ⊢
    rw [e]; ring
  · have := ((up hc').sub ((n2.comp (h := fun δ => x δ ξ) δ xδ).mul_const T)).sub
      (HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => ((tδ i).mul (zδ' i)).const_mul (n i))
    refine this.congr_deriv ?_
    have e : ∑ i, n i * (-u i (z i δ ξ) * z' i δ ξ * z' i δ ξ + t i (z i δ ξ) * z'' i δ ξ) =
        -∑ i, n i * (u i (z i δ ξ) * z' i δ ξ ^ 2 - t i (z i δ ξ) * z'' i δ ξ) := by
      rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
    simp only [Function.comp] at e ⊢
    rw [e]; ring

/-- "It closes": with `T` minus the ratio of the mixed second slope to that in `x`, `F_δξ` is 0 at the middle. (`k = T g + w`, `w = x g' + h'`.) -/
theorem mixed_is_zero {ι : Type*} [Fintype ι] {n u t g g' w : ι → ℝ} {N x : ℝ} (hx : ∑ i, n i * (u i * g i ^ 2) + N / x ^ 2 ≠ 0) :
    let T := -(∑ i, n i * (u i * w i * g i - t i * g' i)) / (∑ i, n i * (u i * g i ^ 2) + N / x ^ 2)
    ∑ i, n i * (u i * (T * g i + w i) * g i - t i * g' i) + N * T / x ^ 2 = 0 := by
  intro T
  have e : ∑ i, n i * (u i * (T * g i + w i) * g i - t i * g' i) = T * ∑ i, n i * (u i * g i ^ 2) + ∑ i, n i * (u i * w i * g i - t i * g' i) := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  have hT : T * (∑ i, n i * (u i * g i ^ 2) + N / x ^ 2) = -(∑ i, n i * (u i * w i * g i - t i * g' i)) := div_mul_cancel₀ _ hx
  rw [e]
  have : N * T / x ^ 2 = T * (N / x ^ 2) := by ring
  rw [this]; linarith

end Surpyval.OffsetBoundsFloors

#print axioms Surpyval.OffsetBoundsFloors.cell_ceiling
#print axioms Surpyval.OffsetBoundsFloors.floor_at_one_offset
#print axioms Surpyval.OffsetBoundsFloors.second_slopes
#print axioms Surpyval.OffsetBoundsFloors.floor_on_cell
#print axioms Surpyval.OffsetBoundsFloors.last_term
#print axioms Surpyval.OffsetBoundsFloors.slopes_on_cell
#print axioms Surpyval.OffsetBoundsFloors.mixed_is_zero
