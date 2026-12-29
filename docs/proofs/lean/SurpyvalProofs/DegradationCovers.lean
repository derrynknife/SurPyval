import SurpyvalProofs.DegradationWienerExists

/-!
# The ceiling for a Wiener process with stresses

Theorem 10 of `degradation_joint.rst`: bounds of `Q = n * log S` over a simplex from tangent planes at its centre, and
outside a simplex from its boundary. With tools for the same steps of the gamma process: the log of a sum of
exponentials is convex, a convex function lies above its tangent plane, and what is true on the boundary of a set
holds beyond it.
-/

open Filter Topology Set Matrix Real

namespace Surpyval.DegradationCovers

open Surpyval.DegradationDirections Surpyval.DegradationWiener Surpyval.DegradationWienerExists

variable {ι : Type*} {q : ℕ}

/-! ## Tools -/

/-- The log of a sum of exponentials of linear functions is convex. -/
theorem log_sum_convex {G : Finset ι} (hG : G.Nonempty) {a : ι → ℝ} (ha : ∀ j ∈ G, 0 < a j) (s : ι → Fin q → ℝ) :
    ConvexOn ℝ univ fun g => log (expSum G a s g) := by
  refine ⟨convex_univ, fun x _ y _ α β hα hβ hαβ => ?_⟩
  have hx := expSum_pos hG ha s x
  have hy := expSum_pos hG ha s y
  set X := expSum G a s x with hX
  set Y := expSum G a s y with hY
  simp only [smul_eq_mul]
  rw [← log_rpow hx, ← log_rpow hy, ← log_mul (rpow_pos_of_pos hx _).ne' (rpow_pos_of_pos hy _).ne']
  refine log_le_log (expSum_pos hG ha s _) ?_
  -- each term by the weighted means of two numbers
  have h1 : ∀ j ∈ G, a j * exp (-((α • x + β • y) ⬝ᵥ s j)) ≤ X ^ α * Y ^ β * (α * (a j * exp (-(x ⬝ᵥ s j)) / X) + β * (a j * exp (-(y ⬝ᵥ s j)) / Y)) := by
    intro j hj
    have px : 0 < a j * exp (-(x ⬝ᵥ s j)) := mul_pos (ha j hj) (exp_pos _)
    have py : 0 < a j * exp (-(y ⬝ᵥ s j)) := mul_pos (ha j hj) (exp_pos _)
    have h2 := geom_mean_le_arith_mean2_weighted hα hβ (div_pos px hx).le (div_pos py hy).le hαβ
    have e : a j * exp (-((α • x + β • y) ⬝ᵥ s j)) = (a j * exp (-(x ⬝ᵥ s j))) ^ α * (a j * exp (-(y ⬝ᵥ s j))) ^ β := by
      rw [mul_rpow (ha j hj).le (exp_pos _).le, mul_rpow (ha j hj).le (exp_pos _).le, ← Real.exp_mul, ← Real.exp_mul,
        mul_mul_mul_comm, ← rpow_add (ha j hj), hαβ, rpow_one, ← Real.exp_add]
      congr 2
      simp only [add_dotProduct, smul_dotProduct, smul_eq_mul]; ring
    rw [e]
    rw [div_rpow px.le hx.le, div_rpow py.le hy.le] at h2
    have hXa := rpow_pos_of_pos hx α
    have hYb := rpow_pos_of_pos hy β
    calc (a j * exp (-(x ⬝ᵥ s j))) ^ α * (a j * exp (-(y ⬝ᵥ s j))) ^ β
        = X ^ α * Y ^ β * ((a j * exp (-(x ⬝ᵥ s j))) ^ α / X ^ α * ((a j * exp (-(y ⬝ᵥ s j))) ^ β / Y ^ β)) := by field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_left h2 (by positivity)
  refine (Finset.sum_le_sum h1).trans (le_of_eq ?_)
  rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.sum_div, ← Finset.sum_div]
  change X ^ α * Y ^ β * (α * (X / X) + β * (Y / Y)) = _
  rw [div_self hx.ne', div_self hy.ne', mul_one, mul_one, hαβ, mul_one]

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- A convex function lies above its tangent plane. -/
theorem tangent_below {f : E → ℝ} {C : Set E} (hf : ConvexOn ℝ C f) {c g : E} (hc : c ∈ C) (hg : g ∈ C) {f' : E →L[ℝ] ℝ}
    (hd : HasFDerivAt f f' c) : f c + f' (g - c) ≤ f g := by
  have h1 : HasDerivAt (fun x : ℝ => f (c + x • (g - c))) (f' (g - c)) 0 := by
    have h2 : HasDerivAt (fun x : ℝ => c + x • (g - c)) (g - c) 0 := by
      simpa using ((hasDerivAt_id' (0:ℝ)).smul_const (g - c)).const_add c
    exact HasFDerivAt.comp_hasDerivAt (0:ℝ) (by simpa using hd) h2
  -- the slope towards `g` is no more than the rise to `g`
  have h3 : ∀ᶠ x in 𝓝[>] (0:ℝ), x⁻¹ • (f (c + (0 + x) • (g - c)) - f (c + (0:ℝ) • (g - c))) ≤ f g - f c := by
    filter_upwards [Ioo_mem_nhdsGT (zero_lt_one' ℝ)] with x hx
    have h4 := hf.2 hc hg (sub_nonneg.mpr hx.2.le) hx.1.le (by ring)
    have e : (1 - x) • c + x • g = c + x • (g - c) := by rw [sub_smul, one_smul, smul_sub]; abel
    rw [e] at h4
    simp only [smul_eq_mul] at h4 ⊢
    rw [zero_add, zero_smul, add_zero, inv_mul_le_iff₀ hx.1]
    linarith
  have h5 := (hasDerivAt_iff_tendsto_slope_zero.mp h1).mono_left
    (nhdsWithin_mono (0:ℝ) (s := Ioi 0) (t := {0}ᶜ) fun x hx => mem_compl_singleton_iff.mpr (ne_of_gt hx))
  linarith [le_of_tendsto h5 h3]

/-- A way from a point of a set to one outside it meets the boundary. -/
theorem meets_boundary {K : Set E} {g₀ x : E} (h0 : g₀ ∈ K) (hx : x ∉ K) :
    ∃ w ∈ frontier K, ∃ θ ∈ Icc (0:ℝ) 1, w = (1 - θ) • g₀ + θ • x := by
  by_contra hcon
  push Not at hcon
  have hseg : ∀ w ∈ segment ℝ g₀ x, w ∉ frontier K := by
    rintro w ⟨a, b, ha, hb, hab, rfl⟩ hw
    exact hcon _ hw b ⟨hb, by linarith⟩ (by rw [← hab, add_sub_cancel_right])
  have h1 : segment ℝ g₀ x ⊆ interior K ∪ (closure K)ᶜ := by
    intro w hw
    by_cases h : w ∈ closure K
    · left; by_contra hi; exact hseg w hw ⟨h, hi⟩
    · right; exact h
  rcases (convex_segment g₀ x).isPreconnected.subset_or_subset isOpen_interior isClosed_closure.isOpen_compl
    (disjoint_compl_right.mono_left (interior_subset.trans subset_closure)) h1 with h | h
  · exact hx (interior_subset (h (right_mem_segment ℝ g₀ x)))
  · exact h (left_mem_segment ℝ g₀ x) (subset_closure h0)

/-- A convex function that is no lower at a point `w` than at `g₀` is no lower beyond it. -/
theorem no_lower_beyond {f : E → ℝ} (hf : ConvexOn ℝ univ f) {g₀ x w : E} {θ : ℝ} (hθ : θ ∈ Icc (0:ℝ) 1) (h0 : 0 < θ)
    (hw : w = (1 - θ) • g₀ + θ • x) (h : f g₀ ≤ f w) : f w ≤ f x := by
  have h1 := hf.2 (mem_univ g₀) (mem_univ x) (sub_nonneg.mpr hθ.2) hθ.1 (by ring)
  rw [← hw] at h1
  simp only [smul_eq_mul] at h1
  have h2 := mul_le_mul_of_nonneg_left h (sub_nonneg.mpr hθ.2)
  exact le_of_mul_le_mul_left (by linarith) h0

/-- From a point inside, the boundary is met further on. -/
theorem meets_boundary_beyond {K : Set E} {g₀ x : E} (h0 : g₀ ∈ interior K) (hx : x ∉ K) :
    ∃ w ∈ frontier K, ∃ θ ∈ Icc (0:ℝ) 1, 0 < θ ∧ w = (1 - θ) • g₀ + θ • x := by
  obtain ⟨w, hw, θ, hθ, he⟩ := meets_boundary (interior_subset h0) hx
  refine ⟨w, hw, θ, hθ, lt_of_le_of_ne hθ.1 fun h => ?_, he⟩
  subst h
  rw [sub_zero, one_smul, zero_smul, add_zero] at he
  exact hw.2 (he ▸ h0)

/-! ## Theorem 10 -/

/-- `φ h = log (1 - exp (-h))`. -/
noncomputable def phi (h : ℝ) : ℝ := log (1 - exp (-h))

lemma phi_arg_pos {h : ℝ} (hh : 0 < h) : 0 < 1 - exp (-h) := by
  have := exp_lt_one_iff.mpr (neg_lt_zero.mpr hh); linarith

/-- `φ` rises, -/
lemma phi_mono {h h' : ℝ} (hh : 0 < h) (hle : h ≤ h') : phi h ≤ phi h' := by
  refine log_le_log (phi_arg_pos hh) ?_
  have := Real.exp_le_exp.mpr (neg_le_neg hle); linarith

/-- and is concave. -/
lemma phi_concave : ConcaveOn ℝ (Ioi 0) phi := by
  refine ⟨convex_Ioi 0, fun x hx y hy α β hα hβ hαβ => ?_⟩
  have h1 : α • log (1 - exp (-x)) + β • log (1 - exp (-y)) ≤ log (α • (1 - exp (-x)) + β • (1 - exp (-y))) :=
    strictConcaveOn_log_Ioi.concaveOn.2 (phi_arg_pos hx) (phi_arg_pos hy) hα hβ hαβ
  refine h1.trans (log_le_log ?_ ?_)
  · exact (convex_Ioi (0:ℝ)) (phi_arg_pos hx) (phi_arg_pos hy) hα hβ hαβ
  · have h2 := convexOn_exp.2 (mem_univ (-x)) (mem_univ (-y)) hα hβ hαβ
    simp only [smul_eq_mul] at h2 ⊢
    have e : -(α * x + β * y) = α * -x + β * -y := by ring
    rw [e]
    nlinarith

variable [Fintype ι] {y t : ι → ℝ} {s : ι → Fin q → ℝ}

/-- `u = n * log A`. -/
noncomputable def uPart (y t : ι → ℝ) (s : ι → Fin q → ℝ) (g : Fin q → ℝ) : ℝ :=
  Fintype.card ι * log (squares Finset.univ y t s g)

/-- `h = log (A * T / Y ^ 2)`. -/
noncomputable def hPart (y t : ι → ℝ) (s : ι → Fin q → ℝ) (g : Fin q → ℝ) : ℝ :=
  log (squares Finset.univ y t s g * allTime t s g / total y ^ 2)

/-- `Q = n * log S`: twice the negative log-likelihood with the best drift and variance, but for a constant
(`wiener_best_at_clock`). -/
noncomputable def bigQ (y t : ι → ℝ) (s : ι → Fin q → ℝ) (g : Fin q → ℝ) : ℝ := Fintype.card ι * log (left y t s g)

lemma squares_pos (ht : ∀ j, 0 < t j) (hY : total y ≠ 0) (g : Fin q → ℝ) : 0 < squares Finset.univ y t s g := by
  rw [squares_moved]
  refine expSum_pos ?_ (fun j hj => coef_pos ht hj) s g
  by_contra h
  rw [Finset.not_nonempty_iff_eq_empty] at h
  exact hY (Finset.sum_eq_zero fun j _ => by_contra fun hj => by
    have := mem_moved.mpr hj; rw [h] at this; exact Finset.notMem_empty _ this)

/-- **Theorem 10** of degradation_joint.rst, second sentence, first half: `u` is convex. -/
theorem uPart_convex (ht : ∀ j, 0 < t j) (hY : total y ≠ 0) : ConvexOn ℝ univ (uPart y t s) := by
  have hne : (moved y).Nonempty := by
    by_contra h
    rw [Finset.not_nonempty_iff_eq_empty] at h
    exact hY (Finset.sum_eq_zero fun j _ => by_contra fun hj => by
      have := mem_moved.mpr hj; rw [h] at this; exact Finset.notMem_empty _ this)
  have := (log_sum_convex hne (fun j hj => coef_pos (y := y) ht hj) s).smul (Nat.cast_nonneg (Fintype.card ι) : (0:ℝ) ≤ _)
  refine this.congr fun g _ => ?_
  simp only [uPart, smul_eq_mul, squares_moved]
  rfl

lemma nonempty_of_total (hY : total y ≠ 0) : Nonempty ι := by
  by_contra h
  rw [not_nonempty_iff] at h
  exact hY (by simp [total])

/-- second half: `h` is convex. -/
theorem hPart_convex (ht : ∀ j, 0 < t j) (hY : total y ≠ 0) : ConvexOn ℝ univ (hPart y t s) := by
  have := nonempty_of_total hY
  have hn : (0:ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have h1 : ConvexOn ℝ univ fun g => log (squares Finset.univ y t s g) := by
    have := (uPart_convex (s := s) ht hY).smul (inv_nonneg.mpr hn.le)
    refine this.congr fun g _ => ?_
    simp only [uPart, smul_eq_mul]; field_simp
  have h2 : ConvexOn ℝ univ fun g => log (allTime t s g) := by
    refine (log_sum_convex Finset.univ_nonempty (fun j _ => ht j) fun j => -s j).congr fun g _ => ?_
    simp [expSum, allTime, onClock]
  refine ((h1.add h2).add_const (-log (total y ^ 2))).congr fun g _ => ?_
  simp only [hPart, Pi.add_apply]
  rw [log_div (mul_pos (squares_pos ht hY g) (allTime_pos ht g)).ne' (pow_ne_zero 2 hY),
    log_mul (squares_pos ht hY g).ne' (allTime_pos ht g).ne']
  ring

/-- `Q = u + n * φ h`, where `S > 0`; and there `h > 0`. -/
lemma bigQ_eq (ht : ∀ j, 0 < t j) (hY : total y ≠ 0) (g : Fin q → ℝ) :
    (0 < left y t s g ↔ 0 < hPart y t s g) ∧
      (0 < left y t s g → bigQ y t s g = uPart y t s g + Fintype.card ι * phi (hPart y t s g)) := by
  have := nonempty_of_total hY
  have hA := squares_pos (s := s) ht hY g
  have hT := allTime_pos (s := s) ht g
  have hY2 : 0 < total y ^ 2 := by positivity
  have h1 : exp (-hPart y t s g) = total y ^ 2 / (squares Finset.univ y t s g * allTime t s g) := by
    rw [hPart, Real.exp_neg, exp_log (by positivity), inv_div]
  have h2 : left y t s g = squares Finset.univ y t s g * (1 - exp (-hPart y t s g)) := by
    rw [h1, left]; field_simp
  constructor
  · rw [hPart, log_pos_iff (by positivity), one_lt_div hY2, left, sub_pos, div_lt_iff₀ hT]
  · intro hS
    have h3 : 0 < 1 - exp (-hPart y t s g) := by
      rw [h2] at hS; exact (mul_pos_iff_of_pos_left hA).mp hS
    rw [bigQ, h2, log_mul hA.ne' h3.ne', uPart, phi]; ring

/-- **Theorem 10** of degradation_joint.rst, on a simplex. `c` is any point of it, `u'` and `h'` the slopes of `u` and `h` at `c`, and
`v i` the corners. If the tangent plane of `h` is above 0 at every corner, `Q` is at least the least of `u i + n * φ (h i)`
over the corners, with `u i` and `h i` the values of the tangent planes there. -/
theorem wiener_cover_simplex {κ : Type*} (ht : ∀ j, 0 < t j) (hY : total y ≠ 0) {v : κ → Fin q → ℝ} {c : Fin q → ℝ}
    {u' h' : (Fin q → ℝ) →L[ℝ] ℝ} (hu : HasFDerivAt (uPart y t s) u' c) (hh : HasFDerivAt (hPart y t s) h' c)
    (hpos : ∀ i, 0 < hPart y t s c + h' (v i - c)) {g : Fin q → ℝ} (hg : g ∈ convexHull ℝ (range v)) :
    ∃ i, uPart y t s c + u' (v i - c) + Fintype.card ι * phi (hPart y t s c + h' (v i - c)) ≤ bigQ y t s g := by
  let C : Set (Fin q → ℝ) := {x | 0 < hPart y t s c + h' (x - c)}
  have hC : Convex ℝ C := by
    intro x hx z hz α β hα hβ hαβ
    have e : hPart y t s c + h' (α • x + β • z - c) = α * (hPart y t s c + h' (x - c)) + β * (hPart y t s c + h' (z - c)) := by
      have : α • x + β • z - c = α • (x - c) + β • (z - c) := by
        rw [smul_sub, smul_sub, sub_add_sub_comm, ← add_smul, hαβ, one_smul]
      rw [this, map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
      linear_combination (-(hPart y t s c)) * hαβ
    change 0 < hPart y t s c + h' (α • x + β • z - c)
    rw [e]
    exact (convex_Ioi (0:ℝ)) hx hz hα hβ hαβ
  have hconc : ConcaveOn ℝ C fun x => uPart y t s c + u' (x - c) + Fintype.card ι * phi (hPart y t s c + h' (x - c)) := by
    refine ⟨hC, fun x hx z hz α β hα hβ hαβ => ?_⟩
    have h1 := phi_concave.2 hx hz hα hβ hαβ
    have : α • x + β • z - c = α • (x - c) + β • (z - c) := by
      rw [smul_sub, smul_sub, sub_add_sub_comm, ← add_smul, hαβ, one_smul]
    simp only [this, map_add, map_smul, smul_eq_mul] at h1 ⊢
    have e : α * (hPart y t s c + h' (x - c)) + β * (hPart y t s c + h' (z - c)) =
        hPart y t s c + (α * h' (x - c) + β * h' (z - c)) := by linear_combination (hPart y t s c) * hαβ
    rw [e] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg (Fintype.card ι) : (0:ℝ) ≤ _)
    have h3 : α * uPart y t s c + β * uPart y t s c = uPart y t s c := by rw [← add_mul, hαβ, one_mul]
    nlinarith
  obtain ⟨_, ⟨i, rfl⟩, hi⟩ := hconc.exists_le_of_mem_convexHull (by rintro _ ⟨i, rfl⟩; exact hpos i) hg
  refine ⟨i, hi.trans ?_⟩
  have hgC : g ∈ C := convexHull_min (by rintro _ ⟨i, rfl⟩; exact hpos i) hC hg
  have h1 := tangent_below (uPart_convex (s := s) ht hY) (mem_univ c) (mem_univ g) hu
  have h2 := tangent_below (hPart_convex (s := s) ht hY) (mem_univ c) (mem_univ g) hh
  have hgC' : 0 < hPart y t s c + h' (g - c) := hgC
  have h3 : 0 < hPart y t s g := lt_of_lt_of_le hgC' h2
  rw [(bigQ_eq ht hY g).2 ((bigQ_eq ht hY g).1.mpr h3)]
  have h4 := mul_le_mul_of_nonneg_left (phi_mono hgC' h2) (Nat.cast_nonneg (Fintype.card ι) : (0:ℝ) ≤ _)
  linarith

/-- **Theorem 10** of degradation_joint.rst, outside. If on the whole boundary of a set around `g₀` (a simplex on the page)
`u ≥ u g₀`, `h ≥ h g₀` and `Q ≥ L`, then `Q ≥ L` outside it. (`S > 0` at `g₀`, as at a fit.) -/
theorem wiener_cover_outside (ht : ∀ j, 0 < t j) (hY : total y ≠ 0) {K : Set (Fin q → ℝ)}
    {g₀ : Fin q → ℝ} (hS : 0 < left y t s g₀) (h0 : g₀ ∈ interior K) {L : ℝ}
    (hb : ∀ w ∈ frontier K, uPart y t s g₀ ≤ uPart y t s w ∧ hPart y t s g₀ ≤ hPart y t s w ∧ L ≤ bigQ y t s w)
    {g : Fin q → ℝ} (hg : g ∉ K) : L ≤ bigQ y t s g := by
  obtain ⟨w, hw, θ, hθ, hθ0, he⟩ := meets_boundary_beyond h0 hg
  obtain ⟨h1, h2, h3⟩ := hb w hw
  have h4 := no_lower_beyond (uPart_convex (s := s) ht hY) hθ hθ0 he h1
  have h5 := no_lower_beyond (hPart_convex (s := s) ht hY) hθ hθ0 he h2
  refine h3.trans ?_
  have p0 := (bigQ_eq ht hY g₀).1.mp hS
  have pw := p0.trans_le h2
  rw [(bigQ_eq ht hY w).2 ((bigQ_eq ht hY w).1.mpr pw), (bigQ_eq ht hY g).2 ((bigQ_eq ht hY g).1.mpr (pw.trans_le h5))]
  have := mul_le_mul_of_nonneg_left (phi_mono pw h5) (Nat.cast_nonneg (Fintype.card ι) : (0:ℝ) ≤ _)
  linarith

end Surpyval.DegradationCovers

#print axioms Surpyval.DegradationCovers.uPart_convex
#print axioms Surpyval.DegradationCovers.hPart_convex
#print axioms Surpyval.DegradationCovers.wiener_cover_simplex
#print axioms Surpyval.DegradationCovers.wiener_cover_outside
