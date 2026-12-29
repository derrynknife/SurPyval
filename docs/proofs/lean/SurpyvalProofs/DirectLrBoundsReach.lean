import Mathlib

/-!
# How far the end of a likelihood-ratio bound can be

Lemma 2, Theorem 2 and Theorem 3 of `direct_lr_bounds.rst`, for any concave function `l` on a convex set `U` of a space
of any number of dimensions. `U` stands for the points with `b > 0`, `l` for the log-likelihood less its highest value,
which it has at `0`; a *member* is a point of `U` with `-d ≤ l x`. Slopes and directions are linear functions of the
point, so that `a x` is what the page writes `a · x`.
-/

open Real Set Filter Topology

namespace Surpyval.DirectLrBoundsReach

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {U : Set E} {l : E → ℝ}

/-- A concave function is below its tangents. -/
lemma below_tangent (hl : ConcaveOn ℝ U l) {x : E} (hx : x ∈ U) {s : E →L[ℝ] ℝ} (hs : HasFDerivAt l s x) {y : E}
    (hy : y ∈ U) : l y ≤ l x + s (y - x) := by
  have line : HasDerivAt (fun t : ℝ => l (x + t • (y - x))) (s (y - x)) 0 := by
    have h1 : HasDerivAt (fun t : ℝ => x + t • (y - x)) (y - x) 0 := by
      have := ((hasDerivAt_id' (0 : ℝ)).smul_const (y - x)).const_add x
      rwa [one_smul] at this
    have h2 : HasFDerivAt l s (x + (0 : ℝ) • (y - x)) := by rwa [zero_smul, add_zero]
    exact h2.comp_hasDerivAt (0 : ℝ) h1
  have lim := (hasDerivAt_iff_tendsto_slope.1 line).mono_left
    (nhdsWithin_mono 0 (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun x hx => (mem_Ioi.1 hx).ne'))
  have : l y - l x ≤ s (y - x) := by
    refine ge_of_tendsto lim ?_
    filter_upwards [Ioo_mem_nhdsGT (zero_lt_one' ℝ)] with t ht
    have c := hl.2 hx hy (show 0 ≤ 1 - t by linarith [ht.2]) ht.1.le (by ring)
    have e : (1 - t) • x + t • y = x + t • (y - x) := by rw [sub_smul, smul_sub, one_smul]; abel
    rw [e] at c
    simp only [smul_eq_mul] at c
    simp only [slope, vsub_eq_sub, sub_zero, zero_smul, add_zero, smul_eq_mul]
    rw [inv_mul_eq_div, le_div_iff₀ ht.1]; linarith
  linarith

/-! ## Lemma 2 -/

section Fence

variable {ι : Type*} [Fintype ι] {d : ℝ} {x : ι → E} {a : ι → E →L[ℝ] ℝ}

/-- **Lemma 2** of direct_lr_bounds.rst, first part: each member is on the near side of the plane that a look at a place `x j`
gives, with `a j` minus the slope there. -/
theorem fence_plane (hl : ConcaveOn ℝ U l) {p : E} (hp : p ∈ U) {s : E →L[ℝ] ℝ} (hs : HasFDerivAt l (-s) p) {y : E}
    (hy : y ∈ U) (hd : -d ≤ l y) : s y ≤ l p + d + s p := by
  have := below_tangent hl hp hs hy
  have e : (-s) (y - p) = -(s y - s p) := by rw [← map_sub]; rfl
  linarith

/-- **Lemma 2**, second part: if the `a j` span and a sum of them with weights above 0 is 0, every direction is a sum of them
with no weight below 0. -/
theorem fence_every_direction (spans : ⊤ ≤ Submodule.span ℝ (range a)) {nu : ι → ℝ} (pos : ∀ j, 0 < nu j)
    (zero : ∑ j, nu j • a j = 0) (w : E →L[ℝ] ℝ) : ∃ lam : ι → ℝ, (∀ j, 0 ≤ lam j) ∧ w = ∑ j, lam j • a j := by
  obtain ⟨c, hc⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 (spans (Submodule.mem_top (x := w)))
  let t : ℝ := ∑ j, |c j| / nu j
  refine ⟨fun j => c j + t * nu j, fun j => ?_, ?_⟩
  · have h1 : |c j| / nu j ≤ t :=
      Finset.single_le_sum (f := fun j => |c j| / nu j) (fun i _ => div_nonneg (abs_nonneg _) (pos i).le) (Finset.mem_univ j)
    have h2 := (div_le_iff₀ (pos j)).1 h1
    linarith [neg_abs_le (c j)]
  · simp only [add_smul, mul_smul, Finset.sum_add_distrib, ← Finset.smul_sum, zero, smul_zero, add_zero, hc]

/-- **Lemma 2**, third part: `w · x ≤ W(w)` for each member, `W(w)` the same sum of the planes' numbers. -/
theorem fence_reach (hl : ConcaveOn ℝ U l) (hx : ∀ j, x j ∈ U) (ha : ∀ j, HasFDerivAt l (-a j) (x j)) {lam : ι → ℝ}
    (hlam : ∀ j, 0 ≤ lam j) {y : E} (hy : y ∈ U) (hd : -d ≤ l y) :
    (∑ j, lam j • a j) y ≤ ∑ j, lam j * (l (x j) + d + a j (x j)) := by
  have e : (∑ j, lam j • a j) y = ∑ j, lam j * a j y := by simp
  rw [e]
  exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (fence_plane hl (hx j) (ha j) hy hd) (hlam j)

/-- The weights that are worked out give the direction but for a rest `rho`: with no member further from the top than `far`,
`|rho| far` is added. -/
theorem fence_reach_with_rest (hl : ConcaveOn ℝ U l) (hx : ∀ j, x j ∈ U) (ha : ∀ j, HasFDerivAt l (-a j) (x j))
    {lam : ι → ℝ} (hlam : ∀ j, 0 ≤ lam j) {w rho : E →L[ℝ] ℝ} (hw : w = ∑ j, lam j • a j + rho) {far : ℝ} {y : E}
    (hy : y ∈ U) (hd : -d ≤ l y) (hfar : ‖y‖ ≤ far) :
    w y ≤ ∑ j, lam j * (l (x j) + d + a j (x j)) + ‖rho‖ * far := by
  have h1 := fence_reach hl hx ha hlam hy hd
  have h2 : rho y ≤ ‖rho‖ * far :=
    (le_abs_self _).trans ((rho.le_opNorm y).trans (mul_le_mul_of_nonneg_left hfar (norm_nonneg _)))
  have e : w y = (∑ j, lam j • a j) y + rho y := by rw [hw]; rfl
  linarith

end Fence

/-- How far a member can be, from its number in each unit direction with a rest `eps` for each: the `ϱ` of the page. -/
theorem fence_distance {p : ℕ} {W y : EuclideanSpace ℝ (Fin p)} {eps : ℝ} (e0 : 0 ≤ eps) (small : √p * eps < 1)
    (h : ∀ i, |y i| ≤ W i + eps * ‖y‖) : ‖y‖ ≤ ‖W‖ / (1 - √p * eps) := by
  let one : EuclideanSpace ℝ (Fin p) := WithLp.toLp 2 fun _ => eps * ‖y‖
  have n1 : ‖one‖ = √p * (eps * ‖y‖) := by
    rw [EuclideanSpace.norm_eq]
    simp only [one, Real.norm_eq_abs, sq_abs, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [Real.sqrt_mul (Nat.cast_nonneg p), Real.sqrt_sq (by positivity)]
  have n2 : ‖y‖ ≤ ‖W + one‖ := by
    rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq]
    refine Real.sqrt_le_sqrt (Finset.sum_le_sum fun i _ => ?_)
    have : |y i| ≤ |W i + eps * ‖y‖| := (h i).trans (le_abs_self _)
    simpa [one] using pow_le_pow_left₀ (abs_nonneg _) this 2
  have n3 := n2.trans (norm_add_le _ _)
  rw [n1] at n3
  rw [le_div_iff₀ (by linarith)]; nlinarith

/-! ## Theorem 2 -/

/-- **Theorem 2** of direct_lr_bounds.rst, first part. From a place `x` with the slope `s`, a direction `v` and `mu > 0`: with
`r = s + mu v`, and `W` a number that `r` is not above at any member, no member is further in the direction `v` than
`v x + (l x + d + W - r x) / mu`. -/
theorem reach_from_place (hl : ConcaveOn ℝ U l) {x : E} (hx : x ∈ U) {s : E →L[ℝ] ℝ} (hs : HasFDerivAt l s x)
    (v : E →L[ℝ] ℝ) {mu d W : ℝ} (m0 : 0 < mu) (hW : ∀ y ∈ U, -d ≤ l y → (s + mu • v) y ≤ W) {y : E} (hy : y ∈ U)
    (hd : -d ≤ l y) : v y ≤ v x + (l x + d + W - (s + mu • v) x) / mu := by
  have t := below_tangent hl hx hs hy
  have w := hW y hy hd
  have e : ∀ z, (s + mu • v) z = s z + mu * v z := fun z => rfl
  rw [e] at w ⊢
  rw [map_sub] at t
  rw [← sub_le_iff_le_add', le_div_iff₀ m0]; linarith

/-- **Theorem 2**, second part. The place drawn in towards the top, `s x` with `s = min(1, d / (-l x))`, is a member. (Where
`l x = 0`, that is at the height of the top, Lean's `d / 0` is 0 and `s x` is the top; `x` is itself a member then,
`place_at_height`.) -/
theorem reach_member (hl : ConcaveOn ℝ U l) (top : (0 : E) ∈ U) (zero : l 0 = 0) (highest : ∀ y ∈ U, l y ≤ 0) {x : E}
    (hx : x ∈ U) {d : ℝ} (d0 : 0 < d) :
    min 1 (d / -l x) • x ∈ U ∧ -d ≤ l (min 1 (d / -l x) • x) := by
  have lx := highest x hx
  set s := min 1 (d / -l x) with hs
  have s0 : 0 ≤ s := le_min zero_le_one (div_nonneg d0.le (by linarith))
  have s1 : s ≤ 1 := min_le_left _ _
  have c := hl.2 top hx (sub_nonneg.2 s1) s0 (by ring)
  have m := hl.1 top hx (sub_nonneg.2 s1) s0 (by ring)
  simp only [smul_zero, zero_add, zero, smul_eq_mul, mul_zero] at c m
  refine ⟨m, le_trans ?_ c⟩
  rcases lx.eq_or_lt with h | h
  · rw [h]; linarith
  · have : s * -l x ≤ d := by
      have := mul_le_mul_of_nonneg_right (min_le_right 1 (d / -l x)) (show 0 ≤ -l x by linarith)
      rwa [div_mul_cancel₀ _ (by linarith)] at this
    linarith

omit [NormedAddCommGroup E] [NormedSpace ℝ E] in
lemma place_at_height {x : E} {d : ℝ} (d0 : 0 < d) (h : l x = 0) : -d ≤ l x := by rw [h]; linarith

/-- So the end in a direction, the greatest value among the members, is between the two numbers. -/
theorem reach_encloses (hl : ConcaveOn ℝ U l) (top : (0 : E) ∈ U) (zero : l 0 = 0) (highest : ∀ y ∈ U, l y ≤ 0) {x : E}
    (hx : x ∈ U) {s : E →L[ℝ] ℝ} (hs : HasFDerivAt l s x) (v : E →L[ℝ] ℝ) {mu d W : ℝ} (d0 : 0 < d) (m0 : 0 < mu)
    (hW : ∀ y ∈ U, -d ≤ l y → (s + mu • v) y ≤ W) {m : ℝ} (hm : IsLUB (v '' {y | y ∈ U ∧ -d ≤ l y}) m) :
    v (min 1 (d / -l x) • x) ≤ m ∧ m ≤ v x + (l x + d + W - (s + mu • v) x) / mu :=
  ⟨hm.1 (mem_image_of_mem v (reach_member hl top zero highest hx d0)),
    hm.2 (by rintro _ ⟨y, hy, rfl⟩; exact reach_from_place hl hx hs v m0 hW hy.1 hy.2)⟩

/-! ## Theorem 3 -/

/-- **Theorem 3** of direct_lr_bounds.rst. `Y = N / b` is a ratio of two linear functions with constants added (`N` is the
page's `q - m · θ`; on a flat of held parameters both have constants). If no member is further than `G` beyond `x₀` in the
direction in which `N - Y₀ b` rises, and `b` is above `b₀ > 0` at every member, then no member's `Y` is above
`Y₀ + G / b₀`. -/
theorem reach_ratio (N b : E →ᵃ[ℝ] ℝ) {R : Set E} {x₀ : E} (h₀ : x₀ ∈ R) {Y₀ G b₀ : ℝ} (hY : Y₀ = N x₀ / b x₀) (b0 : 0 < b₀)
    (hb : ∀ y ∈ R, b₀ ≤ b y) (hG : ∀ y ∈ R, (N - Y₀ • b).linear y ≤ (N - Y₀ • b).linear x₀ + G) {y : E} (hy : y ∈ R) :
    N y / b y ≤ Y₀ + G / b₀ := by
  have p := b0.trans_le (hb y hy)
  have p₀ := b0.trans_le (hb x₀ h₀)
  have val : ∀ z, (N - Y₀ • b) z = N z - Y₀ * b z := fun z => rfl
  have z : (N - Y₀ • b) x₀ = 0 := by
    rw [val, hY]; field_simp; ring
  have e : (N - Y₀ • b) y ≤ G := by
    have h := hG y hy
    have l : (N - Y₀ • b).linear (y - x₀) = (N - Y₀ • b) y - (N - Y₀ • b) x₀ := by
      simpa using (N - Y₀ • b).linear_apply_vsub y x₀
    rw [map_sub, z] at l; linarith
  rw [val] at e
  have G0 : 0 ≤ G := by have := hG x₀ h₀; linarith
  have : N y / b y ≤ Y₀ + G / b y := by
    rw [div_le_iff₀ p, add_mul, div_mul_cancel₀ _ p.ne']; linarith
  exact this.trans (by gcongr; exact hb y hy)

end Surpyval.DirectLrBoundsReach

#print axioms Surpyval.DirectLrBoundsReach.fence_plane
#print axioms Surpyval.DirectLrBoundsReach.fence_every_direction
#print axioms Surpyval.DirectLrBoundsReach.fence_reach
#print axioms Surpyval.DirectLrBoundsReach.fence_reach_with_rest
#print axioms Surpyval.DirectLrBoundsReach.fence_distance
#print axioms Surpyval.DirectLrBoundsReach.reach_from_place
#print axioms Surpyval.DirectLrBoundsReach.reach_member
#print axioms Surpyval.DirectLrBoundsReach.reach_encloses
#print axioms Surpyval.DirectLrBoundsReach.reach_ratio
