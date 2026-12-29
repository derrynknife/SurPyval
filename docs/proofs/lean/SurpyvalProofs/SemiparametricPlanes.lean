import Mathlib

/-!
# Regression with a free baseline: a ceiling from tangent planes, with increments held at 0

Theorem 7 of `docs/proofs/semiparametric.rst`. The parameters are `(y, w)` with `w ≥ 0`: `y` in a space with `n` numbers, `w` the rises that the fit has at 0. The log-likelihood `ell` is finite on the
convex set `S` and concave there; off `S` it is minus infinity, and there is nothing to show.

`SlopeAt` is what a slope at `(y₀, 0)` is asked for, where `w = 0` is an edge of the space: on the way to any point of `S` the log-likelihood starts off with that slope. A derivative there gives it (`slopeAt_of_hasFDerivWithinAt`).

* `planes_ceiling`: no parameters have more than the mean of the planes;
* `planes_bounded`: the points as good as a given one are a bounded set.
-/

open Set Filter Topology Finset Matrix

namespace Surpyval.SemiparametricPlanes

variable {n : ℕ} {κ ι : Type*} [Fintype κ] [Fintype ι]

/-- A plane with the slope `(g, h)`, without its height at `0`. -/
def plane (g : Fin n → ℝ) (h : κ → ℝ) (y : Fin n → ℝ) (w : κ → ℝ) : ℝ := g ⬝ᵥ y + h ⬝ᵥ w

/-- The parameters: the first part is free, the second is not below 0. -/
def Legal (S : Set ((Fin n → ℝ) × (κ → ℝ))) : Set ((Fin n → ℝ) × (κ → ℝ)) := {p ∈ S | ∀ k, 0 ≤ p.2 k}

/-- `(g, h)` is the slope of `ell` at `(y₀, 0)`, towards the points of `S` with `w ≥ 0`. -/
def SlopeAt (S : Set ((Fin n → ℝ) × (κ → ℝ))) (ell : (Fin n → ℝ) × (κ → ℝ) → ℝ) (y₀ : Fin n → ℝ) (g : Fin n → ℝ) (h : κ → ℝ) : Prop :=
  ∀ p ∈ Legal S, HasDerivWithinAt (fun t : ℝ => ell ((1 - t) • (y₀, 0) + t • p)) (plane g h (p.1 - y₀) p.2) (Set.Ici 0) 0

/-- A derivative within the parameters is a slope. -/
lemma slopeAt_of_hasFDerivWithinAt {S : Set ((Fin n → ℝ) × (κ → ℝ))} (hS : Convex ℝ S) {ell : (Fin n → ℝ) × (κ → ℝ) → ℝ} {y₀ : Fin n → ℝ} (h0 : (y₀, 0) ∈ S)
    {D : (Fin n → ℝ) × (κ → ℝ) →L[ℝ] ℝ} {g : Fin n → ℝ} {h : κ → ℝ} (hD : HasFDerivWithinAt ell D (Legal S) (y₀, 0)) (e : ∀ y w, D (y, w) = plane g h y w) :
    SlopeAt S ell y₀ g h := by
  intro p hp
  have hl : HasDerivWithinAt (fun t : ℝ => (1 - t) • ((y₀, 0) : (Fin n → ℝ) × (κ → ℝ)) + t • p) (p - (y₀, 0)) (Set.Icc 0 1) 0 := by
    have h1 := (((hasDerivAt_id (0:ℝ)).const_sub 1).smul_const ((y₀, 0) : (Fin n → ℝ) × (κ → ℝ))).add ((hasDerivAt_id (0:ℝ)).smul_const p)
    refine (h1.congr_deriv ?_).hasDerivWithinAt
    simp [sub_eq_neg_add]
  have hm : MapsTo (fun t : ℝ => (1 - t) • ((y₀, 0) : (Fin n → ℝ) × (κ → ℝ)) + t • p) (Set.Icc 0 1) (Legal S) := fun t ht =>
    ⟨hS h0 hp.1 (by linarith [ht.2]) ht.1 (by ring), fun k => by simpa using mul_nonneg ht.1 (hp.2 k)⟩
  have h2 := HasFDerivWithinAt.comp_hasDerivWithinAt_of_eq (0:ℝ) hD hl hm (by simp)
  have h3 : D (p - (y₀, 0)) = plane g h (p.1 - y₀) p.2 := by rw [← e]; congr 1; ext <;> simp
  rw [h3] at h2
  exact h2.mono_of_mem_nhdsWithin (Icc_mem_nhdsGE one_pos)

/-- A concave function is below its tangent plane. -/
lemma below_plane {S : Set ((Fin n → ℝ) × (κ → ℝ))} {ell : (Fin n → ℝ) × (κ → ℝ) → ℝ} (hc : ConcaveOn ℝ S ell) {y₀ g : Fin n → ℝ} {h : κ → ℝ} (h0 : (y₀, 0) ∈ S)
    (hs : SlopeAt S ell y₀ g h) {p : (Fin n → ℝ) × (κ → ℝ)} (hp : p ∈ Legal S) : ell p ≤ ell (y₀, 0) + plane g h (p.1 - y₀) p.2 := by
  have h1 := (hasDerivWithinAt_iff_tendsto_slope' (show (0:ℝ) ∉ Set.Ioi (0:ℝ) by simp)).1 ((hs p hp).mono Ioi_subset_Ici_self)
  have h2 : ∀ᶠ t in 𝓝[>] (0:ℝ), ell p - ell (y₀, 0) ≤ slope (fun t : ℝ => ell ((1 - t) • (y₀, 0) + t • p)) 0 t := by
    filter_upwards [Ioo_mem_nhdsGT (one_pos)] with t ht
    have h3 := hc.2 h0 hp.1 (by linarith [ht.2] : 0 ≤ 1 - t) ht.1.le (by ring)
    simp only [slope_def_field, sub_zero, one_smul, zero_smul, add_zero]
    rw [le_div_iff₀ ht.1]
    simp only [smul_eq_mul] at h3 ⊢
    linarith
  linarith [ge_of_tendsto h1 h2]

variable {S : Set ((Fin n → ℝ) × (κ → ℝ))} {ell : (Fin n → ℝ) × (κ → ℝ) → ℝ} {y g : ι → Fin n → ℝ} {h : ι → κ → ℝ} {c : ι → ℝ}

/-- The mean of the planes. -/
lemma mean_of_planes (hc : ConcaveOn ℝ S ell) (hy : ∀ j, (y j, 0) ∈ S) (hs : ∀ j, SlopeAt S ell (y j) (g j) (h j)) (c0 : ∀ j, 0 < c j) (c1 : ∑ j, c j = 1)
    (hg : ∑ j, c j • g j = 0) {p : (Fin n → ℝ) × (κ → ℝ)} (hp : p ∈ Legal S) :
    ell p ≤ ∑ j, c j * (ell (y j, 0) - g j ⬝ᵥ y j) + ∑ k, (∑ j, c j * h j k) * p.2 k := by
  have h1 : ∑ j, c j * ell p ≤ ∑ j, c j * (ell (y j, 0) + plane (g j) (h j) (p.1 - y j) p.2) :=
    sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (below_plane hc (hy j) (hs j) hp) (c0 j).le
  rw [← sum_mul, c1, one_mul] at h1
  refine h1.trans_eq ?_
  have h2 : ∑ j, c j * (g j ⬝ᵥ p.1) = 0 := by
    have := congrArg (fun v => v ⬝ᵥ p.1) hg
    simpa [sum_dotProduct] using this
  have h3 : ∑ j, c j * (h j ⬝ᵥ p.2) = ∑ k, (∑ j, c j * h j k) * p.2 k := by
    simp only [dotProduct, mul_sum, sum_mul]; rw [sum_comm]; exact sum_congr rfl fun k _ => sum_congr rfl fun j _ => by ring
  rw [← h3, ← sum_add_distrib]
  have e : ∀ j, c j * (ell (y j, 0) + plane (g j) (h j) (p.1 - y j) p.2) = (c j * (ell (y j, 0) - g j ⬝ᵥ y j) + c j * (h j ⬝ᵥ p.2)) + c j * (g j ⬝ᵥ p.1) := fun j => by
    simp only [plane, dotProduct_sub]; ring
  simp only [e, sum_add_distrib, h2, add_zero]

/-- **Theorem 7** of semiparametric.rst, the ceiling: from the values and the slopes at points `(y j, 0)`, with weights above 0 that add up to 1, that make the slopes in `y` cancel and those in `w`
add up to nothing above 0, no parameters with `w ≥ 0` have a log-likelihood above the mean of `ell j - g j ⬝ y j`. -/
theorem planes_ceiling (hc : ConcaveOn ℝ S ell) (hy : ∀ j, (y j, 0) ∈ S) (hs : ∀ j, SlopeAt S ell (y j) (g j) (h j)) (c0 : ∀ j, 0 < c j) (c1 : ∑ j, c j = 1)
    (hg : ∑ j, c j • g j = 0) (hh : ∀ k, ∑ j, c j * h j k ≤ 0) {p : (Fin n → ℝ) × (κ → ℝ)} (hp : p ∈ S) (hw : ∀ k, 0 ≤ p.2 k) :
    ell p ≤ ∑ j, c j * (ell (y j, 0) - g j ⬝ᵥ y j) := by
  have h1 := mean_of_planes hc hy hs c0 c1 hg ⟨hp, hw⟩
  have h2 : ∑ k, (∑ j, c j * h j k) * p.2 k ≤ 0 := sum_nonpos fun k _ => mul_nonpos_of_nonpos_of_nonneg (hh k) (hw k)
  linarith

/-- **Theorem 7** of semiparametric.rst, the second part: if the slopes in `y` span the space and those in `w` add up to less than 0 in every part, the points at least as good as a given one are a bounded set.
(That there are `n + 1` planes is not needed.) -/
theorem planes_bounded [Nonempty ι] (hc : ConcaveOn ℝ S ell) (hy : ∀ j, (y j, 0) ∈ S) (hs : ∀ j, SlopeAt S ell (y j) (g j) (h j)) (c0 : ∀ j, 0 < c j) (c1 : ∑ j, c j = 1)
    (hg : ∑ j, c j • g j = 0) (hspan : Submodule.span ℝ (range g) = ⊤) (hh : ∀ k, ∑ j, c j * h j k < 0) (t : ℝ) :
    Bornology.IsBounded {p : (Fin n → ℝ) × (κ → ℝ) | p ∈ S ∧ (∀ k, 0 ≤ p.2 k) ∧ t ≤ ell p} := by
  classical
  set B := ∑ j, c j * (ell (y j, 0) - g j ⬝ᵥ y j) with hB
  -- the rises
  have hW : ∀ k, ∃ W, ∀ p ∈ {p : (Fin n → ℝ) × (κ → ℝ) | p ∈ S ∧ (∀ k, 0 ≤ p.2 k) ∧ t ≤ ell p}, |p.2 k| ≤ W := fun k => by
    refine ⟨(B - t) / (-∑ j, c j * h j k), fun p hp => ?_⟩
    have h1 := mean_of_planes hc hy hs c0 c1 hg ⟨hp.1, hp.2.1⟩
    have h2 : ∑ i, (∑ j, c j * h j i) * p.2 i ≤ (∑ j, c j * h j k) * p.2 k := by
      rw [← add_sum_erase _ _ (mem_univ k)]
      have : ∑ i ∈ univ.erase k, (∑ j, c j * h j i) * p.2 i ≤ 0 := sum_nonpos fun i _ => mul_nonpos_of_nonpos_of_nonneg (hh i).le (hp.2.1 i)
      linarith
    rw [abs_of_nonneg (hp.2.1 k), le_div_iff₀ (by linarith [hh k])]
    linarith [hp.2.2]
  choose W hW using hW
  -- the slopes in `y`, each from below, and so from above
  have low : ∃ A : ι → ℝ, ∀ p ∈ {p : (Fin n → ℝ) × (κ → ℝ) | p ∈ S ∧ (∀ k, 0 ≤ p.2 k) ∧ t ≤ ell p}, ∀ j, A j ≤ g j ⬝ᵥ p.1 := by
    refine ⟨fun j => t - ell (y j, 0) + g j ⬝ᵥ y j - ∑ k, |h j k| * W k, fun p hp j => ?_⟩
    have h1 := below_plane hc (hy j) (hs j) (show p ∈ Legal S from ⟨hp.1, hp.2.1⟩)
    have h2 : h j ⬝ᵥ p.2 ≤ ∑ k, |h j k| * W k := sum_le_sum fun k _ =>
      (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hW k p hp) (abs_nonneg _))
    simp only [plane, dotProduct_sub] at h1
    linarith [hp.2.2]
  obtain ⟨A, hA⟩ := low
  have two : ∀ j, ∃ G, ∀ p ∈ {p : (Fin n → ℝ) × (κ → ℝ) | p ∈ S ∧ (∀ k, 0 ≤ p.2 k) ∧ t ≤ ell p}, |g j ⬝ᵥ p.1| ≤ G := fun j => by
    refine ⟨max |A j| |(-∑ i ∈ univ.erase j, c i * A i) / c j|, fun p hp => ?_⟩
    have h2 : ∑ i, c i * (g i ⬝ᵥ p.1) = 0 := by
      have := congrArg (fun v => v ⬝ᵥ p.1) hg
      simpa [sum_dotProduct] using this
    rw [← add_sum_erase _ _ (mem_univ j)] at h2
    have h3 : ∑ i ∈ univ.erase j, c i * A i ≤ ∑ i ∈ univ.erase j, c i * (g i ⬝ᵥ p.1) := sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hA p hp i) (c0 i).le
    have h4 : g j ⬝ᵥ p.1 ≤ (-∑ i ∈ univ.erase j, c i * A i) / c j := by rw [le_div_iff₀ (c0 j)]; linarith
    exact abs_le_max_abs_abs (hA p hp j) h4
  -- every number of `y` is made of them
  have hy' : ∀ v : Fin n → ℝ, ∃ G, ∀ p ∈ {p : (Fin n → ℝ) × (κ → ℝ) | p ∈ S ∧ (∀ k, 0 ≤ p.2 k) ∧ t ≤ ell p}, |v ⬝ᵥ p.1| ≤ G := fun v => by
    have hv : v ∈ Submodule.span ℝ (range g) := hspan ▸ Submodule.mem_top
    induction hv using Submodule.span_induction with
    | mem x hx => obtain ⟨j, rfl⟩ := hx; exact two j
    | zero => exact ⟨0, fun p _ => by simp⟩
    | add x z _ _ hx hz =>
      obtain ⟨a, ha⟩ := hx; obtain ⟨b, hb⟩ := hz
      exact ⟨a + b, fun p hp => by rw [add_dotProduct]; exact (abs_add_le _ _).trans (add_le_add (ha p hp) (hb p hp))⟩
    | smul r x _ hx =>
      obtain ⟨a, ha⟩ := hx
      exact ⟨|r| * a, fun p hp => by rw [smul_dotProduct, smul_eq_mul, abs_mul]; exact mul_le_mul_of_nonneg_left (ha p hp) (abs_nonneg r)⟩
  choose V hV using fun i : Fin n => hy' (Pi.single i 1)
  refine (Metric.isBounded_iff_subset_closedBall 0).2 ⟨max (∑ i, |V i|) (∑ k, |W k|), fun p hp => ?_⟩
  rw [mem_closedBall_zero_iff, Prod.norm_def]
  refine max_le_max ((pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_) ((pi_norm_le_iff_of_nonneg (by positivity)).2 fun k => ?_)
  · have := hV i p hp
    rw [single_one_dotProduct] at this
    exact (this.trans (le_abs_self _)).trans (single_le_sum (f := fun i => |V i|) (fun _ _ => abs_nonneg _) (mem_univ i))
  · exact ((hW k p hp).trans (le_abs_self _)).trans (single_le_sum (f := fun k => |W k|) (fun _ _ => abs_nonneg _) (mem_univ k))

#print axioms planes_ceiling
#print axioms planes_bounded

end Surpyval.SemiparametricPlanes
