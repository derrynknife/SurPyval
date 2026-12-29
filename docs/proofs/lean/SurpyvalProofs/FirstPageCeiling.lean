import Mathlib

/-!
# The fit in hand: Theorems 5 and 6 and the corollary

The page "Proofs That a Fit Has a Solution", its part "The fit in hand". `ℓ` is any concave function on a convex set of
parameters, in any number `d ≥ 1` of them. From its slopes at a few points around the fit, computed to within `ρ`, comes a
number that `ℓ` is nowhere further above its value at the fit than (`model.maximum_gap`), and a ball outside of which it is
lower than at the fit.
-/

open Real Set Filter Topology InnerProductSpace

namespace Surpyval.FirstPageCeiling

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]

/-- A concave function lies below its tangent plane at a point at which it has one. -/
lemma below_plane {D : Set E} {f : E → ℝ} (hf : ConcaveOn ℝ D f) {x y g : E} (hx : x ∈ D) (hy : y ∈ D)
    (hg : HasGradientAt f g x) : f y ≤ f x + ⟪g, y - x⟫_ℝ := by
  have hline : HasDerivAt (fun t : ℝ => f (x + t • (y - x))) ⟪g, y - x⟫_ℝ 0 := by
    have h1 : HasDerivAt (fun t : ℝ => x + t • (y - x)) (y - x) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (y - x)).const_add x
    have h2 : HasFDerivAt f (toDual ℝ E g) (x + (0 : ℝ) • (y - x)) := by simpa using hg.hasFDerivAt
    have e := h2.comp_hasDerivAt (0 : ℝ) h1
    rwa [toDual_apply_apply] at e
  have hlow : ∀ t ∈ Ioo (0 : ℝ) 1, f y - f x ≤ slope (fun t : ℝ => f (x + t • (y - x))) 0 t := by
    intro t ht
    have := hf.2 hx hy (show 0 ≤ 1 - t by linarith [ht.2]) ht.1.le (by ring)
    rw [show (1 - t) • x + t • y = x + t • (y - x) by module] at this
    simp only [smul_eq_mul] at this
    rw [slope_def_field, zero_smul, add_zero, sub_zero, le_div_iff₀ ht.1]
    linarith
  have := ge_of_tendsto ((hasDerivAt_iff_tendsto_slope.mp hline).mono_left
    (nhdsWithin_mono 0 (fun t (ht : t ∈ Ioi (0 : ℝ)) => (ne_of_gt ht)))) (b := f y - f x) (by
      filter_upwards [Ioo_mem_nhdsGT (show (0 : ℝ) < 1 by norm_num)] with t ht using hlow t ht)
  linarith

variable {ι : Type*} [Fintype ι]

/-- **Theorem 5** of "Proofs That a Fit Has a Solution". `ℓ` is concave, and the slopes `g j` at the points `θ j` have 0 in the
triangle (for more points, the body) that they span. Then `ℓ` is nowhere above the mix of its tangent planes. -/
theorem ceiling_of_slopes {D : Set E} {ℓ : E → ℝ} (hℓ : ConcaveOn ℝ D ℓ) {θ g : ι → E} (hθ : ∀ j, θ j ∈ D)
    (hg : ∀ j, HasGradientAt ℓ (g j) (θ j)) {c : ι → ℝ} (hc : ∀ j, 0 ≤ c j) (hc1 : ∑ j, c j = 1)
    (h0 : ∑ j, c j • g j = 0) {x : E} (hx : x ∈ D) : ℓ x ≤ ∑ j, c j * (ℓ (θ j) - ⟪g j, θ j⟫_ℝ) := by
  have h1 : ∑ j, c j * ⟪g j, x⟫_ℝ = 0 := by
    have := congrArg (fun v => ⟪v, x⟫_ℝ) h0
    simpa [sum_inner, inner_smul_left] using this
  calc ℓ x = ∑ j, c j * ℓ x := by rw [← Finset.sum_mul, hc1, one_mul]
    _ ≤ ∑ j, c j * (ℓ (θ j) + ⟪g j, x - θ j⟫_ℝ) :=
        Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (below_plane hℓ (hθ j) hx (hg j)) (hc j)
    _ = ∑ j, c j * (ℓ (θ j) - ⟪g j, θ j⟫_ℝ) + ∑ j, c j * ⟪g j, x⟫_ℝ := by
        rw [← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun j _ => by rw [inner_sub_right]; ring
    _ = _ := by rw [h1, add_zero]

/-- The form of **Theorem 5** that SurPyval uses, which needs slopes only: `x₀` is the fit and `g₀` the slope there. -/
theorem ceiling_of_slopes_only {D : Set E} {ℓ : E → ℝ} (hℓ : ConcaveOn ℝ D ℓ) {θ g : ι → E} (hθ : ∀ j, θ j ∈ D)
    (hg : ∀ j, HasGradientAt ℓ (g j) (θ j)) {x₀ g₀ : E} (hx₀ : x₀ ∈ D) (hg₀ : HasGradientAt ℓ g₀ x₀) {c : ι → ℝ}
    (hc : ∀ j, 0 ≤ c j) (hc1 : ∑ j, c j = 1) (h0 : ∑ j, c j • g j = 0) {x : E} (hx : x ∈ D) :
    ℓ x - ℓ x₀ ≤ ∑ j, c j * ⟪g₀ - g j, θ j - x₀⟫_ℝ := by
  have h1 := ceiling_of_slopes hℓ hθ hg hc hc1 h0 hx
  have h2 : ∑ j, c j * ⟪g j, x₀⟫_ℝ = 0 := by
    have := congrArg (fun v => ⟪v, x₀⟫_ℝ) h0
    simpa [sum_inner, inner_smul_left] using this
  have h3 : ∑ j, c j * (ℓ (θ j) - ⟪g j, θ j⟫_ℝ) ≤ ∑ j, c j * (ℓ x₀ + ⟪g₀, θ j - x₀⟫_ℝ - ⟪g j, θ j⟫_ℝ) :=
    Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (by linarith [below_plane hℓ hx₀ (hθ j) hg₀]) (hc j)
  have h4 : ∑ j, c j * (ℓ x₀ + ⟪g₀, θ j - x₀⟫_ℝ - ⟪g j, θ j⟫_ℝ)
      = ℓ x₀ + ∑ j, c j * ⟪g₀ - g j, θ j - x₀⟫_ℝ - ∑ j, c j * ⟪g j, x₀⟫_ℝ := by
    have : ℓ x₀ = ∑ j, c j * ℓ x₀ := by rw [← Finset.sum_mul, hc1, one_mul]
    nth_rw 2 [this]
    rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by rw [inner_sub_left, inner_sub_right (g j)]; ring
  linarith

/-! ## The regular simplex -/

/-- `d` parameters. -/
abbrev Params (d : ℕ) := EuclideanSpace ℝ (Fin d)

/-- The `d + 1` corners of a regular simplex, each of length 1: all as far from each other. -/
structure RegularSimplex {d : ℕ} (e : Fin (d + 1) → Params d) : Prop where
  unit : ∀ j, ‖e j‖ = 1
  apart : ∃ r : ℝ, 0 < r ∧ ∀ i j, i ≠ j → dist (e i) (e j) = r

section
variable {d : ℕ} {e : Fin (d + 1) → Params d}

/-- The corners have the sum 0, and any two of them the same inner product, `-1 / d`. -/
lemma RegularSimplex.gram (he : RegularSimplex e) (hd : 0 < d) :
    ∑ j, e j = 0 ∧ ∀ i j, ⟪e i, e j⟫_ℝ = if i = j then (1 : ℝ) else -1 / (d : ℝ) := by
  obtain ⟨r, hr, hr'⟩ := he.apart
  have self : ∀ i, ⟪e i, e i⟫_ℝ = 1 := fun i => by rw [real_inner_self_eq_norm_sq, he.unit]; norm_num
  set c := 1 - r ^ 2 / 2 with ec
  have off : ∀ i j, i ≠ j → ⟪e i, e j⟫_ℝ = c := fun i j hij => by
    have h1 := hr' i j hij
    rw [dist_eq_norm] at h1
    have h2 := norm_sub_sq_real (e i) (e j)
    rw [h1, he.unit, he.unit] at h2
    rw [ec]; linarith
  have hc : c < 1 := by rw [ec]; have := pow_pos hr 2; linarith
  -- inner products with a mix
  have mix : ∀ (a : Fin (d + 1) → ℝ) (i), ⟪e i, ∑ j, a j • e j⟫_ℝ = a i * (1 - c) + c * ∑ j, a j := by
    intro a i
    rw [inner_sum, Finset.mul_sum, ← Finset.add_sum_erase _ _ (Finset.mem_univ i),
      ← Finset.add_sum_erase _ (fun j => c * a j) (Finset.mem_univ i), inner_smul_right, self]
    have : ∑ j ∈ Finset.univ.erase i, ⟪e i, a j • e j⟫_ℝ = ∑ j ∈ Finset.univ.erase i, c * a j :=
      Finset.sum_congr rfl fun j hj => by rw [inner_smul_right, off i j (Finset.ne_of_mem_erase hj).symm]; ring
    rw [this]; ring
  -- `d + 1` vectors in `d` numbers are dependent
  have dep : ¬LinearIndependent ℝ e := fun hli => by
    have := hli.fintype_card_le_finrank
    simp at this
  obtain ⟨a, ha, i₀, hi₀⟩ := Fintype.not_linearIndependent_iff.mp dep
  have eq : ∀ i, a i = a i₀ := fun i => by
    have h1 := mix a i
    have h2 := mix a i₀
    rw [ha, inner_zero_right] at h1 h2
    have : (a i - a i₀) * (1 - c) = 0 := by linarith
    rcases mul_eq_zero.mp this with h | h <;> linarith
  have sum0 : ∑ j, e j = 0 := by
    have : a i₀ • ∑ j, e j = 0 := by
      rw [Finset.smul_sum, ← ha]; exact Finset.sum_congr rfl fun j _ => by rw [eq j]
    exact (smul_eq_zero.mp this).resolve_left hi₀
  refine ⟨sum0, fun i j => ?_⟩
  have hc' : c = -1 / d := by
    have := mix (fun _ => 1) i₀
    simp only [one_smul, sum0, inner_zero_right, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
      one_mul, Nat.cast_add, Nat.cast_one] at this
    have hd' : (d : ℝ) ≠ 0 := by positivity
    rw [eq_div_iff hd']; linarith
  split_ifs with hij
  · rw [hij, self]
  · rw [off i j hij, hc']

/-- For every direction `u` some corner has `u · e j ≤ -1 / d`: the simplex with the corners `-e j` contains the ball of radius
`1 / d`. -/
lemma RegularSimplex.reaches (he : RegularSimplex e) (hd : 0 < d) {u : Params d} (hu : ‖u‖ = 1) :
    ∃ j, ⟪u, e j⟫_ℝ ≤ -1 / d := by
  obtain ⟨sum0, gram⟩ := he.gram hd
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  by_contra! hn
  set t : Fin (d + 1) → ℝ := fun j => ⟪u, e j⟫_ℝ with et
  have t0 : ∑ j, t j = 0 := by rw [et, ← inner_sum, sum0, inner_zero_right]
  have t1 : ∀ j, t j ≤ 1 := fun j => by
    have := real_inner_le_norm u (e j)
    rwa [hu, he.unit, one_mul] at this
  -- `v = d / (d + 1) ∑ t j • e j` has the same inner products with all corners as `u`, so the squares add up to `(d + 1) / d`
  have sq : ∑ j, t j ^ 2 = (d + 1) / d := by
    set v : Params d := ∑ j, t j • e j with ev
    have hv : ∀ i, ⟪v, e i⟫_ℝ = (d + 1) / d * t i := fun i => by
      rw [ev, sum_inner, ← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
      have h1 : ∑ j ∈ Finset.univ.erase i, ⟪t j • e j, e i⟫_ℝ = ∑ j ∈ Finset.univ.erase i, t j * (-1 / d) :=
        Finset.sum_congr rfl fun j hj => by
          rw [inner_smul_left, gram, ite_eq_right (Finset.ne_of_mem_erase hj)]; simp
      have h2 : ∑ j ∈ Finset.univ.erase i, t j = -t i := by
        have := Finset.add_sum_erase _ t (Finset.mem_univ i); linarith
      rw [h1, ← Finset.sum_mul, h2, inner_smul_left, gram, ite_eq_left rfl]
      simp only [conj_trivial, mul_one]; field_simp
    -- the corners span
    have span : ∀ w : Params d, (∀ i, ⟪w, e i⟫_ℝ = 0) → w = 0 := by
      have li : LinearIndependent ℝ fun j : Fin d => e j.succ := by
        rw [Fintype.linearIndependent_iff]
        intro a ha
        have key : ∀ i : Fin d, a i * ((d + 1) / d) = (∑ j, a j) / d := fun i => by
          have := congrArg (fun w => ⟪w, e i.succ⟫_ℝ) ha
          simp only [sum_inner, inner_zero_left] at this
          rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)] at this
          have h1 : ∑ j ∈ Finset.univ.erase i, ⟪a j • e j.succ, e i.succ⟫_ℝ = ∑ j ∈ Finset.univ.erase i, a j * (-1 / d) :=
            Finset.sum_congr rfl fun j hj => by
              rw [inner_smul_left, gram, ite_eq_right (fun h => Finset.ne_of_mem_erase hj (Fin.succ_injective _ h))]; simp
          have h2 : ∑ j ∈ Finset.univ.erase i, a j = ∑ j, a j - a i := by
            have := Finset.add_sum_erase _ a (Finset.mem_univ i); linarith
          rw [h1, ← Finset.sum_mul, h2, inner_smul_left, gram, ite_eq_left rfl] at this
          simp only [conj_trivial, mul_one] at this
          field_simp at this ⊢
          linarith
        have tot : (∑ i, a i) * ((d + 1) / d) = ∑ i, a i := by
          rw [Finset.sum_mul, Finset.sum_congr rfl fun i _ => key i]
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          field_simp
        have z : ∑ i, a i = 0 := by
          have : (∑ i, a i) * (1 / d) = 0 := by
            have e1 : ((d : ℝ) + 1) / d = 1 + 1 / d := by field_simp
            rw [e1] at tot; linarith
          rcases mul_eq_zero.mp this with h | h
          · exact h
          · exact absurd h (by positivity)
        intro i
        have := key i
        rw [z, zero_div] at this
        rcases mul_eq_zero.mp this with h | h
        · exact h
        · exact absurd h (by positivity)
      have top : Submodule.span ℝ (range fun j : Fin d => e j.succ) = ⊤ :=
        li.span_eq_top_of_card_eq_finrank' (by simp)
      intro w hw
      have : w ∈ (Submodule.span ℝ (range fun j : Fin d => e j.succ))ᗮ := by
        rw [Submodule.mem_orthogonal]
        intro z hz
        induction hz using Submodule.span_induction with
        | mem z hz => obtain ⟨j, rfl⟩ := hz; rw [real_inner_comm]; exact hw _
        | zero => exact inner_zero_left _
        | add a b _ _ ha hb => rw [inner_add_left, ha, hb, add_zero]
        | smul c a _ ha => rw [inner_smul_left, ha, mul_zero]
      rw [top, Submodule.top_orthogonal_eq_bot] at this
      exact (Submodule.mem_bot ℝ).mp this
    have hv' : v = (((d : ℝ) + 1) / d) • u := by
      refine sub_eq_zero.mp (span _ fun i => ?_)
      rw [inner_sub_left, hv, inner_smul_left]; simp [et]
    have h1 : ⟪u, v⟫_ℝ = ∑ j, t j ^ 2 := by
      rw [ev, inner_sum]
      exact Finset.sum_congr rfl fun j _ => by rw [inner_smul_right, sq]
    rw [← h1, hv', inner_smul_right, real_inner_self_eq_norm_sq, hu]; ring
  have nn : ∀ j, 0 ≤ (t j + 1 / d) * (1 - t j) := fun j =>
    mul_nonneg (by have := hn j; rw [neg_div] at this; linarith) (by linarith [t1 j])
  have total : ∑ j, (t j + 1 / d) * (1 - t j) = 0 := by
    have : ∀ j, (t j + 1 / d) * (1 - t j) = (1 - 1 / d) * t j - t j ^ 2 + 1 / d := fun j => by ring
    rw [Finset.sum_congr rfl fun j _ => this j, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, t0, sq]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_add, Nat.cast_one]
    field_simp; ring
  have each : ∀ j, t j = 1 := fun j => by
    have := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => nn j).mp total j (Finset.mem_univ j)
    rcases mul_eq_zero.mp this with h | h
    · have := hn j; rw [neg_div] at this; linarith
    · linarith
  rw [Finset.sum_congr rfl fun j _ => each j] at t0
  simp at t0
  linarith
end

set_option linter.deprecated false in
/-- If for every direction some point is ahead, 0 is a mix of the points. -/
lemma zero_is_mix [Nonempty ι] {g : ι → E} (h : ∀ u : E, ‖u‖ = 1 → ∃ j, 0 < ⟪u, g j⟫_ℝ) :
    ∃ c : ι → ℝ, (∀ j, 0 ≤ c j) ∧ ∑ j, c j = 1 ∧ ∑ j, c j • g j = 0 := by
  classical
  let F : (ι → ℝ) →ₗ[ℝ] E := ∑ j, (LinearMap.proj j).smulRight (g j)
  have hF : ∀ c, F c = ∑ j, c j • g j := fun c => by simp [F]
  have cF : Continuous F := by
    rw [show (F : (ι → ℝ) → E) = fun c => ∑ j, c j • g j from funext hF]; fun_prop
  by_contra! hn
  have hnot : (0 : E) ∉ F '' stdSimplex ℝ ι := by
    rintro ⟨c, hc, e⟩
    exact hn c hc.1 hc.2 (by rw [← hF, e])
  obtain ⟨f, u, h1, h2⟩ := geometric_hahn_banach_point_closed ((convex_stdSimplex ℝ ι).linear_image F)
    ((isCompact_stdSimplex ℝ ι).image cF).isClosed hnot
  rw [map_zero] at h1
  set v := (toDual ℝ E).symm f with ev
  have fv : ∀ x, f x = ⟪v, x⟫_ℝ := fun x => by rw [ev, toDual_symm_apply]
  have pos : ∀ j, 0 < ⟪v, g j⟫_ℝ := fun j => by
    rw [← fv]
    refine h1.trans (h2 _ ⟨Pi.single j 1, single_mem_stdSimplex ℝ j, ?_⟩)
    rw [hF, Finset.sum_eq_single j] <;> simp +contextual
  obtain ⟨j₀⟩ := ‹Nonempty ι›
  have hv : v ≠ 0 := fun h => by have := pos j₀; rw [h, inner_zero_left] at this; exact lt_irrefl _ this
  have hv' : 0 < ‖v‖ := norm_pos_iff.mpr hv
  obtain ⟨j, hj⟩ := h (-(‖v‖⁻¹ • v)) (by rw [norm_neg, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hv'.ne'])
  rw [inner_neg_left, inner_smul_left] at hj
  have := mul_pos (inv_pos.mpr hv') (pos j)
  simp only [conj_trivial] at hj
  linarith

/-! ## Theorem 6 -/

/-- What SurPyval has in hand: `f` is `ℓ` in the units `p` of its standard errors, with the fit at `p = 0`; the corners `e`;
`η`; the slopes as computed at the fit, `G₀`, and at the points `p j = G₀ + η e j`, `G`; and the true ones, `g₀` and `g`. -/
structure InHand {d : ℕ} (D : Set (Params d)) (f : Params d → ℝ) (e : Fin (d + 1) → Params d) (η ρ : ℝ) (G₀ g₀ : Params d)
    (G g : Fin (d + 1) → Params d) : Prop where
  d_pos : 0 < d
  concave : ConcaveOn ℝ D f
  simplex : RegularSimplex e
  /-- the fit and the points are parameters -/
  fit_mem : 0 ∈ D
  mem : ∀ j, G₀ + η • e j ∈ D
  /-- the true slopes -/
  slope₀ : HasGradientAt f g₀ 0
  slope : ∀ j, HasGradientAt f (g j) (G₀ + η • e j)
  /-- each slope is computed to within `ρ` -/
  near₀ : ‖G₀ - g₀‖ ≤ ρ
  near : ∀ j, ‖G j - g j‖ ≤ ρ
  small : ρ < η / (2 * d)
  /-- the check that the code makes -/
  check : ∀ j, ‖G j + η • e j‖ < η / (2 * d)

section
variable {d : ℕ} {D : Set (Params d)} {f : Params d → ℝ} {e : Fin (d + 1) → Params d} {η ρ : ℝ} {G₀ g₀ : Params d}
  {G g : Fin (d + 1) → Params d}

/-- The number of Theorem 6: `max_j (|G₀ - G j| + 2 ρ) |p j|`. -/
noncomputable def gap (e : Fin (d + 1) → Params d) (η ρ : ℝ) (G₀ : Params d) (G : Fin (d + 1) → Params d) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty fun j => (‖G₀ - G j‖ + 2 * ρ) * ‖G₀ + η • e j‖

/-- The number `r` of the corollary: `η / d - max_j |G j + η e j| - ρ`. -/
noncomputable def reach (e : Fin (d + 1) → Params d) (η ρ : ℝ) (G : Fin (d + 1) → Params d) : ℝ :=
  η / d - Finset.univ.sup' Finset.univ_nonempty (fun j => ‖G j + η • e j‖) - ρ

lemma InHand.eta_pos (H : InHand D f e η ρ G₀ g₀ G g) : 0 < η := by
  have hd : (0 : ℝ) < d := by exact_mod_cast H.d_pos
  have := (norm_nonneg _).trans_lt (H.check 0)
  exact (div_pos_iff_of_pos_right (by positivity)).mp this

/-- `r` is above 0. -/
lemma InHand.reach_pos (H : InHand D f e η ρ G₀ g₀ G g) : 0 < reach e η ρ G := by
  have h1 : Finset.univ.sup' Finset.univ_nonempty (fun j => ‖G j + η • e j‖) < η / (2 * d) :=
    (Finset.sup'_lt_iff _).mpr fun j _ => H.check j
  have h2 := H.small
  have hd : (0 : ℝ) < d := by exact_mod_cast H.d_pos
  have : η / d = η / (2 * d) + η / (2 * d) := by field_simp; ring
  unfold reach; linarith

/-- In every direction some true slope is at least `r` ahead. -/
lemma InHand.ahead (H : InHand D f e η ρ G₀ g₀ G g) {u : Params d} (hu : ‖u‖ = 1) : ∃ j, reach e η ρ G ≤ ⟪u, g j⟫_ℝ := by
  obtain ⟨j, hj⟩ := H.simplex.reaches H.d_pos hu
  refine ⟨j, ?_⟩
  have hη := H.eta_pos
  have h1 : η / d ≤ -(η * ⟪u, e j⟫_ℝ) := by
    have := mul_le_mul_of_nonneg_left hj hη.le
    rw [show η * (-1 / d) = -(η / d) by ring] at this; linarith
  have h2 : -‖G j + η • e j‖ ≤ ⟪u, G j + η • e j⟫_ℝ := by
    have := (abs_le.mp (abs_real_inner_le_norm u (G j + η • e j))).1
    rwa [hu, one_mul] at this
  have h3 : -ρ ≤ ⟪u, g j - G j⟫_ℝ := by
    have := (abs_le.mp (abs_real_inner_le_norm u (g j - G j))).1
    rw [hu, one_mul, norm_sub_rev] at this
    linarith [H.near j]
  have h4 : ⟪u, g j⟫_ℝ = ⟪u, G j + η • e j⟫_ℝ + ⟪u, g j - G j⟫_ℝ - η * ⟪u, e j⟫_ℝ := by
    rw [inner_add_right, inner_sub_right, inner_smul_right]; ring
  have h5 : ‖G j + η • e j‖ ≤ Finset.univ.sup' Finset.univ_nonempty (fun j => ‖G j + η • e j‖) :=
    Finset.le_sup' (fun j => ‖G j + η • e j‖) (Finset.mem_univ j)
  unfold reach; linarith

/-- Each term of the bound. -/
lemma InHand.term_le (H : InHand D f e η ρ G₀ g₀ G g) (j) : ⟪g₀ - g j, G₀ + η • e j⟫_ℝ ≤ gap e η ρ G₀ G := by
  have h1 : ‖g₀ - g j‖ ≤ ‖G₀ - G j‖ + 2 * ρ := by
    have : g₀ - g j = (G₀ - G j) + ((G j - g j) - (G₀ - g₀)) := by abel
    rw [this]
    refine (norm_add_le _ _).trans (add_le_add le_rfl ((norm_sub_le _ _).trans ?_))
    linarith [H.near j, H.near₀]
  have h2 : (‖G₀ - G j‖ + 2 * ρ) * ‖G₀ + η • e j‖ ≤ gap e η ρ G₀ G :=
    Finset.le_sup' (fun j => (‖G₀ - G j‖ + 2 * ρ) * ‖G₀ + η • e j‖) (Finset.mem_univ j)
  exact (real_inner_le_norm _ _).trans ((mul_le_mul_of_nonneg_right h1 (norm_nonneg _)).trans h2)

/-- **Theorem 6** of "Proofs That a Fit Has a Solution". Let every computed slope be within `ρ < η / (2 d)` of the true one. Then
`ℓ` is nowhere more than `max_j (|G₀ - G j| + 2 ρ) |p j|` above its value at the fit. -/
theorem fit_gap (H : InHand D f e η ρ G₀ g₀ G g) {p : Params d} (hp : p ∈ D) : f p ≤ f 0 + gap e η ρ G₀ G := by
  obtain ⟨c, hc, hc1, h0⟩ := zero_is_mix (g := g) fun u hu => by
    obtain ⟨j, hj⟩ := H.ahead hu
    exact ⟨j, H.reach_pos.trans_le hj⟩
  have h1 := ceiling_of_slopes_only H.concave H.mem H.slope H.fit_mem H.slope₀ hc hc1 h0 hp
  have h2 : ∑ j, c j * ⟪g₀ - g j, G₀ + η • e j - 0⟫_ℝ ≤ ∑ j, c j * gap e η ρ G₀ G :=
    Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (by rw [sub_zero]; exact H.term_le j) (hc j)
  rw [← Finset.sum_mul, hc1, one_mul] at h2
  linarith

/-- The **corollary** of Theorem 6: with `B` that number and `r = η / d - max_j |G j + η e j| - ρ`, `ℓ` is lower than at the fit
wherever `|p| > B / r`. -/
theorem fit_ball (H : InHand D f e η ρ G₀ g₀ G g) {p : Params d} (hp : p ∈ D)
    (hpr : gap e η ρ G₀ G / reach e η ρ G < ‖p‖) : f p < f 0 := by
  have hr := H.reach_pos
  have hB : 0 ≤ gap e η ρ G₀ G := by
    have := fit_gap H H.fit_mem; linarith
  have hp0 : 0 < ‖p‖ := (div_nonneg hB hr.le).trans_lt hpr
  obtain ⟨j, hj⟩ := H.ahead (u := -(‖p‖⁻¹ • p))
    (by rw [norm_neg, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hp0.ne'])
  rw [inner_neg_left, inner_smul_left] at hj
  simp only [conj_trivial] at hj
  have h1 : ⟪g j, p⟫_ℝ ≤ -(reach e η ρ G * ‖p‖) := by
    rw [real_inner_comm]
    have := mul_le_mul_of_nonneg_right hj hp0.le
    have e : -(‖p‖⁻¹ * ⟪p, g j⟫_ℝ) * ‖p‖ = -⟪p, g j⟫_ℝ := by field_simp
    linarith
  have h2 := below_plane H.concave (H.mem j) hp (H.slope j)
  have h3 := below_plane H.concave H.fit_mem (H.mem j) H.slope₀
  rw [sub_zero] at h3
  have h4 := H.term_le j
  rw [inner_sub_left] at h4
  rw [inner_sub_right] at h2
  have h5 := (div_lt_iff₀ hr).mp hpr
  linarith

/-- So where that ball lies in the parameter space, `ℓ` has a highest point, and it is in the ball. -/
theorem fit_ball_highest (H : InHand D f e η ρ G₀ g₀ G g) (hD : IsOpen D)
    (hb : Metric.closedBall 0 (gap e η ρ G₀ G / reach e η ρ G) ⊆ D) :
    ∃ p ∈ Metric.closedBall 0 (gap e η ρ G₀ G / reach e η ρ G), ∀ q ∈ D, f q ≤ f p := by
  have hB : 0 ≤ gap e η ρ G₀ G := by
    have := fit_gap H H.fit_mem; linarith
  have h0 : (0 : Params d) ∈ Metric.closedBall 0 (gap e η ρ G₀ G / reach e η ρ G) :=
    Metric.mem_closedBall_self (div_nonneg hB H.reach_pos.le)
  obtain ⟨p, hp, hmax⟩ := (isCompact_closedBall (0 : Params d) _).exists_isMaxOn ⟨0, h0⟩
    ((H.concave.continuousOn hD).mono hb)
  refine ⟨p, hp, fun q hq => ?_⟩
  by_cases hq' : q ∈ Metric.closedBall (0 : Params d) (gap e η ρ G₀ G / reach e η ρ G)
  · exact hmax hq'
  · rw [Metric.mem_closedBall, dist_zero_right, not_le] at hq'
    exact (fit_ball H hq hq').le.trans (hmax h0)
end

/-! ### The check that the code makes: the corners of a simplex that holds the ball -/

/-- If the points `d R e j` are all in a convex set, so is the ball of radius `R` around 0. -/
theorem simplex_holds_ball {d : ℕ} {e : Fin (d + 1) → Params d} (he : RegularSimplex e) (hd : 0 < d) {D : Set (Params d)}
    (hD : Convex ℝ D) {R : ℝ} (hR : 0 ≤ R) (h : ∀ j, (d * R) • e j ∈ D) : Metric.closedBall (0 : Params d) R ⊆ D := by
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  rcases hR.eq_or_lt with rfl | hR
  · intro x hx
    rw [Metric.closedBall_zero, mem_singleton_iff] at hx
    have := h 0
    rwa [mul_zero, zero_smul, ← hx] at this
  set H := convexHull ℝ (range fun j => (d * R) • e j) with eH
  have hHD : H ⊆ D := convexHull_min (by rintro _ ⟨j, rfl⟩; exact h j) hD
  have hHc : IsClosed H := ((finite_range _).isCompact_convexHull ℝ).isClosed
  refine Subset.trans ?_ hHD
  rw [← closure_ball (0 : Params d) hR.ne']
  refine hHc.closure_subset_iff.mpr fun x hx => ?_
  rw [Metric.mem_ball, dist_zero_right] at hx
  obtain ⟨c, hc, hc1, h0⟩ := zero_is_mix (g := fun j => (d * R) • e j - x) fun u hu => by
    obtain ⟨j, hj⟩ := he.reaches hd (u := -u) (by rw [norm_neg, hu])
    refine ⟨j, ?_⟩
    rw [inner_neg_left, neg_div] at hj
    have h1 : R ≤ d * R * ⟪u, e j⟫_ℝ := by
      have := mul_le_mul_of_nonneg_left (neg_le_neg_iff.mp hj) (mul_pos hd' hR).le
      rwa [show (d : ℝ) * R * (1 / d) = R by field_simp] at this
    have h2 : ⟪u, x⟫_ℝ ≤ ‖x‖ := by have := real_inner_le_norm u x; rwa [hu, one_mul] at this
    rw [inner_sub_right, inner_smul_right]; linarith
  have : x = ∑ j, c j • ((d * R) • e j) := by
    have : ∑ j, c j • ((d * R) • e j - x) = ∑ j, c j • ((d * R) • e j) - x := by
      simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, hc1, one_smul]
    rw [h0] at this; exact (sub_eq_zero.mp this.symm).symm
  rw [this]
  exact (convex_convexHull ℝ _).sum_mem (fun j _ => hc j) hc1 fun j _ => subset_convexHull ℝ _ ⟨j, rfl⟩

/-- What a fit called `"verified"` has shown: with the points `d B / r e j` inside the parameters there is a highest point, it is
within `B / r` of the fit, and it is higher than the fit by `B` at most. -/
theorem fit_verified {d : ℕ} {D : Set (Params d)} {f : Params d → ℝ} {e : Fin (d + 1) → Params d} {η ρ : ℝ} {G₀ g₀ : Params d}
    {G g : Fin (d + 1) → Params d} (H : InHand D f e η ρ G₀ g₀ G g) (hD : IsOpen D)
    (hc : ∀ j, (d * (gap e η ρ G₀ G / reach e η ρ G)) • e j ∈ D) :
    ∃ p ∈ D, ‖p‖ ≤ gap e η ρ G₀ G / reach e η ρ G ∧ (∀ q ∈ D, f q ≤ f p) ∧ f p ≤ f 0 + gap e η ρ G₀ G := by
  have hB : 0 ≤ gap e η ρ G₀ G := by
    have := fit_gap H H.fit_mem; linarith
  have hb := simplex_holds_ball H.simplex H.d_pos H.concave.1 (div_nonneg hB H.reach_pos.le) hc
  obtain ⟨p, hp, hq⟩ := fit_ball_highest H hD hb
  exact ⟨p, hb hp, by rwa [Metric.mem_closedBall, dist_zero_right] at hp, hq, fit_gap H (hb hp)⟩

/-! ### In the parameters themselves -/

/-- `ℓ` in the units `p` of `θ = x₀ + S p`: it is concave there, and its slopes are `Sᵀ ∇ℓ`. -/
theorem slopes_in_units {d : ℕ} {U : Set (Params d)} {ℓ : Params d → ℝ} (hℓ : ConcaveOn ℝ U ℓ) (x₀ : Params d)
    (S : Params d ≃L[ℝ] Params d) :
    ConcaveOn ℝ {p | x₀ + S p ∈ U} (fun p => ℓ (x₀ + S p)) ∧
    ∀ p γ, HasGradientAt ℓ γ (x₀ + S p) →
      HasGradientAt (fun p => ℓ (x₀ + S p)) (ContinuousLinearMap.adjoint (S : Params d →L[ℝ] Params d) γ) p := by
  constructor
  · have e : ∀ (p q : Params d) (s t : ℝ), s + t = 1 → x₀ + S (s • p + t • q) = s • (x₀ + S p) + t • (x₀ + S q) := by
      intro p q s t hst
      rw [map_add, map_smul, map_smul, smul_add, smul_add]
      have : x₀ = s • x₀ + t • x₀ := by rw [← add_smul, hst, one_smul]
      nth_rw 1 [this]; abel
    refine ⟨fun p hp q hq s t hs ht hst => ?_, fun p hp q hq s t hs ht hst => ?_⟩
    · show x₀ + S (s • p + t • q) ∈ U
      rw [e p q s t hst]; exact hℓ.1 hp hq hs ht hst
    · show _ ≤ ℓ (x₀ + S (s • p + t • q))
      rw [e p q s t hst]; exact hℓ.2 hp hq hs ht hst
  · intro p γ hγ
    have h1 : HasFDerivAt (fun p => x₀ + S p) (S : Params d →L[ℝ] Params d) p :=
      (S : Params d →L[ℝ] Params d).hasFDerivAt.const_add x₀
    have h2 := hγ.hasFDerivAt.comp p h1
    rw [hasGradientAt_iff_hasFDerivAt]
    refine h2.congr_fderiv ?_
    ext v
    simp [toDual_apply_apply, ContinuousLinearMap.adjoint_inner_left]

/-- **Theorem 6** in the parameters `θ = x₀ + S p`, for any matrix `S` that can be inverted: `ℓ` is nowhere further above its value
at the fit `x₀` than that number. -/
theorem fit_gap_units {d : ℕ} {U : Set (Params d)} {ℓ : Params d → ℝ} {x₀ : Params d} {S : Params d ≃L[ℝ] Params d}
    {e : Fin (d + 1) → Params d} {η ρ : ℝ} {G₀ g₀ : Params d} {G g : Fin (d + 1) → Params d}
    (H : InHand {p | x₀ + S p ∈ U} (fun p => ℓ (x₀ + S p)) e η ρ G₀ g₀ G g) {θ : Params d} (hθ : θ ∈ U) :
    ℓ θ ≤ ℓ x₀ + gap e η ρ G₀ G := by
  have h := fit_gap H (p := S.symm (θ - x₀)) (by simpa using hθ)
  simpa using h

end Surpyval.FirstPageCeiling

#print axioms Surpyval.FirstPageCeiling.ceiling_of_slopes
#print axioms Surpyval.FirstPageCeiling.ceiling_of_slopes_only
#print axioms Surpyval.FirstPageCeiling.fit_gap
#print axioms Surpyval.FirstPageCeiling.fit_ball
#print axioms Surpyval.FirstPageCeiling.fit_ball_highest
#print axioms Surpyval.FirstPageCeiling.slopes_in_units
#print axioms Surpyval.FirstPageCeiling.fit_gap_units
#print axioms Surpyval.FirstPageCeiling.simplex_holds_ball
#print axioms Surpyval.FirstPageCeiling.fit_verified
