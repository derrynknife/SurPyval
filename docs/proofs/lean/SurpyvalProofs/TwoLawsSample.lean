import SurpyvalProofs.RegressionsByMomentsShape

/-!
# The coefficients by moments of a long sample

For Theorems 4 and 5 of `docs/proofs/regressions_by_moments_two_laws.rst`, without any chance yet: `r k` is the
age of the unit `k` over its *true* mean, `z k` its covariates, and the true coefficients are `truth`. If the
means of `(r - 1) u` go to 0, and those of `r u u'` to a matrix with positive eigenvalues, every solution of
equation (1) goes to the truth.
-/

open Real Set Filter Topology Matrix
open Surpyval.RegressionsByMomentsOneAnswer

namespace Surpyval.TwoLawsSample

variable {p : ℕ}

/-- The mean over the first `N` units. -/
noncomputable def meanOf (f : ℕ → ℝ) (N : ℕ) : ℝ := (∑ k ∈ Finset.range N, f k) / N

lemma meanOf_add (f g : ℕ → ℝ) (N : ℕ) : meanOf (fun k => f k + g k) N = meanOf f N + meanOf g N := by
  simp [meanOf, Finset.sum_add_distrib, add_div]

lemma meanOf_mul (c : ℝ) (f : ℕ → ℝ) (N : ℕ) : meanOf (fun k => c * f k) N = c * meanOf f N := by
  simp [meanOf, ← Finset.mul_sum, mul_div_assoc]

lemma meanOf_sum {κ : Type*} (s : Finset κ) (f : κ → ℕ → ℝ) (N : ℕ) :
    meanOf (fun k => ∑ i ∈ s, f i k) N = ∑ i ∈ s, meanOf (f i) N := by
  simp only [meanOf]; rw [Finset.sum_comm, Finset.sum_div]

lemma meanOf_mono {f g : ℕ → ℝ} (h : ∀ k, f k ≤ g k) (N : ℕ) : meanOf f N ≤ meanOf g N := by
  unfold meanOf; gcongr; exact h _

/-- The first `N` units solve equation (1) at `theta`, each counted once. -/
def SolvesFirst (x : ℕ → ℝ) (z : ℕ → Fin p → ℝ) (N : ℕ) (theta : Fin (p + 1) → ℝ) : Prop :=
  SolvesMoments (fun _ : Fin N => (1 : ℝ)) (fun k : Fin N => x k) (fun k : Fin N => z k) theta

/-- the age that goes with a ratio -/
noncomputable def ageOf (truth : Fin (p + 1) → ℝ) (r : ℕ → ℝ) (z : ℕ → Fin p → ℝ) (k : ℕ) : ℝ :=
  exp (withOne (z k) ⬝ᵥ truth) * r k

lemma ratio_ageOf (truth theta : Fin (p + 1) → ℝ) (r : ℕ → ℝ) (z : ℕ → Fin p → ℝ) {N : ℕ} (k : Fin N) :
    ratio (fun k : Fin N => ageOf truth r z k) (fun k : Fin N => z k) theta k =
      r k * exp (-(withOne (z k) ⬝ᵥ (theta - truth))) := by
  rw [ratio, ageOf, eta, dotProduct_sub, neg_sub, sub_eq_add_neg, exp_add]; ring

lemma solves_iff {truth theta : Fin (p + 1) → ℝ} {r : ℕ → ℝ} {z : ℕ → Fin p → ℝ} {N : ℕ} :
    SolvesFirst (ageOf truth r z) z N theta ↔
      ∀ i, ∑ k ∈ Finset.range N,
        (r k * exp (-(withOne (z k) ⬝ᵥ (theta - truth))) - 1) * withOne (z k) i = 0 := by
  unfold SolvesFirst SolvesMoments
  rw [funext_iff]
  refine forall_congr' fun i => ?_
  simp only [ratio_ageOf, one_mul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply]
  rw [Fin.sum_univ_eq_sum_range
    (fun k => (r k * exp (-(withOne (z k) ⬝ᵥ (theta - truth))) - 1) * withOne (z k) i) N]

lemma dot_le (a b : Fin (p + 1) → ℝ) {M : ℝ} (h : ∀ i, |a i| ≤ M) : |a ⬝ᵥ b| ≤ (p + 1) * M * ‖b‖ := by
  calc |a ⬝ᵥ b| ≤ ∑ i, |a i * b i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i : Fin (p + 1), M * ‖b‖ := by
        refine Finset.sum_le_sum fun i _ => ?_
        rw [abs_mul]
        exact mul_le_mul (h i) (norm_le_pi_norm b i) (abs_nonneg _) ((abs_nonneg _).trans (h i))
    _ = _ := by simp; ring

/-- `a (1 - e^(-a)) ≥ a² / (1 + |a|)`. -/
lemma gain (a : ℝ) : a ^ 2 / (1 + |a|) ≤ a * (1 - exp (-a)) := by
  rcases le_or_gt 0 a with h | h
  · rw [abs_of_nonneg h, div_le_iff₀ (by positivity)]
    have h1 : (1 + a) * exp (-a) ≤ 1 := by
      have := add_one_le_exp a
      rw [exp_neg, ← div_eq_mul_inv, div_le_one (exp_pos a)]; linarith
    nlinarith
  · rw [abs_of_neg h, div_le_iff₀ (by linarith)]
    have h1 := add_one_le_exp (-a)
    nlinarith [mul_pos (neg_pos.mpr h) (neg_pos.mpr h), mul_nonneg (neg_pos.mpr h).le
      (by linarith : 0 ≤ exp (-a) - 1 + a), sq_nonneg a, mul_nonneg (sq_nonneg a) (neg_pos.mpr h).le]

/-- How far a solution can be from the truth. -/
lemma close {truth theta : Fin (p + 1) → ℝ} {r : ℕ → ℝ} {z : ℕ → Fin p → ℝ} {N : ℕ} {l M G : ℝ}
    (hr : ∀ k, 0 < r k) (hu : ∀ k i, |withOne (z k) i| ≤ M)
    (hA : ∀ v : Fin (p + 1) → ℝ, l * ‖v‖ ^ 2 ≤ meanOf (fun k => r k * (withOne (z k) ⬝ᵥ v) ^ 2) N)
    (hg : ∀ i, |meanOf (fun k => (r k - 1) * withOne (z k) i) N| ≤ G)
    (hs : SolvesFirst (ageOf truth r z) z N theta) :
    ‖theta - truth‖ * (l - (p + 1) * M * ((p + 1) * G)) ≤ (p + 1) * G := by
  set d := theta - truth with hd
  set a := fun k => withOne (z k) ⬝ᵥ d with ha
  have hM : 0 ≤ M := (abs_nonneg _).trans (hu 0 0)
  set L := ((p : ℝ) + 1) * M with hL
  have hL0 : 0 ≤ L := by positivity
  have hG : 0 ≤ G := (abs_nonneg _).trans (hg 0)
  have haL : ∀ k, |a k| ≤ L * ‖d‖ := fun k => dot_le _ _ (hu k)
  -- the equations, one mix of them
  have h1 : meanOf (fun k => (r k * exp (-(a k)) - 1) * a k) N = 0 := by
    have h2 : ∀ k, (r k * exp (-(a k)) - 1) * a k =
        ∑ i, d i * ((r k * exp (-(a k)) - 1) * withOne (z k) i) := by
      intro k; rw [ha]; simp only [dotProduct, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring
    simp only [h2]
    rw [meanOf_sum]
    refine Finset.sum_eq_zero fun i _ => ?_
    rw [meanOf_mul, meanOf, solves_iff.mp hs i]; simp
  have h3 : meanOf (fun k => (r k - 1) * a k) N = meanOf (fun k => r k * (a k * (1 - exp (-(a k))))) N := by
    have h4 : ∀ k, (r k - 1) * a k = r k * (a k * (1 - exp (-(a k)))) + (r k * exp (-(a k)) - 1) * a k :=
      fun k => by ring
    simp only [h4]; rw [meanOf_add, h1, add_zero]
  -- its left side is small
  have h5 : meanOf (fun k => (r k - 1) * a k) N ≤ (p + 1) * G * ‖d‖ := by
    have h6 : meanOf (fun k => (r k - 1) * a k) N =
        (fun i => meanOf (fun k => (r k - 1) * withOne (z k) i) N) ⬝ᵥ d := by
      have h7 : ∀ k, (r k - 1) * a k = ∑ i, d i * ((r k - 1) * withOne (z k) i) := by
        intro k; rw [ha]; simp only [dotProduct, Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => by ring
      simp only [h7]; rw [meanOf_sum, dotProduct]
      exact Finset.sum_congr rfl fun i _ => by rw [meanOf_mul]; ring
    rw [h6]; exact (le_abs_self _).trans (dot_le _ _ hg)
  -- and its right side grows with the distance
  have h8 : l * ‖d‖ ^ 2 / (1 + L * ‖d‖) ≤ meanOf (fun k => r k * (a k * (1 - exp (-(a k))))) N := by
    have h9 : ∀ k, 1 / (1 + L * ‖d‖) * (r k * a k ^ 2) ≤ r k * (a k * (1 - exp (-(a k)))) := by
      intro k
      have h10 : a k ^ 2 / (1 + L * ‖d‖) ≤ a k ^ 2 / (1 + |a k|) := by
        gcongr; exact haL k
      have h11 := h10.trans (gain (a k))
      calc 1 / (1 + L * ‖d‖) * (r k * a k ^ 2) = r k * (a k ^ 2 / (1 + L * ‖d‖)) := by ring
        _ ≤ _ := by have := (hr k).le; gcongr
    refine le_trans ?_ (meanOf_mono h9 N)
    rw [meanOf_mul, div_eq_inv_mul, one_div]
    have := hA d
    gcongr
  rcases (norm_nonneg d).eq_or_lt with h0 | h0
  · rw [← h0, zero_mul]; positivity
  · rw [← h3] at h8
    have h12 := h8.trans h5
    rw [div_le_iff₀ (by positivity)] at h12
    have h13 : ‖d‖ * (‖d‖ * (l - L * ((p + 1) * G))) ≤ ‖d‖ * ((p + 1) * G) := by nlinarith
    exact le_of_mul_le_mul_left h13 h0

/-! ## The matrix -/

/-- A matrix with positive eigenvalues bends at least by some amount in every direction. -/
lemma bends {S : Matrix (Fin (p + 1)) (Fin (p + 1)) ℝ} (hS : S.PosDef) :
    ∃ l > 0, ∀ v : Fin (p + 1) → ℝ, l * ‖v‖ ^ 2 ≤ v ⬝ᵥ S *ᵥ v := by
  have hc : Continuous fun v : Fin (p + 1) → ℝ => v ⬝ᵥ S *ᵥ v := by
    simp only [dotProduct, mulVec]; fun_prop
  have hne : (Metric.sphere (0 : Fin (p + 1) → ℝ) 1).Nonempty :=
    NormedSpace.sphere_nonempty.mpr zero_le_one
  obtain ⟨w, hw, hmin⟩ := (isCompact_sphere (0 : Fin (p + 1) → ℝ) 1).exists_isMinOn hne hc.continuousOn
  have hw1 : ‖w‖ = 1 := by simpa using hw
  have hw0 : w ≠ 0 := by intro h; rw [h, norm_zero] at hw1; norm_num at hw1
  refine ⟨w ⬝ᵥ S *ᵥ w, by simpa using hS.dotProduct_mulVec_pos hw0, fun v => ?_⟩
  rcases eq_or_ne v 0 with rfl | hv
  · simp
  have hv0 : 0 < ‖v‖ := norm_pos_iff.mpr hv
  have h1 : (‖v‖⁻¹ • v) ∈ Metric.sphere (0 : Fin (p + 1) → ℝ) 1 := by
    simp [norm_smul, hv0.ne']
  have h2 : w ⬝ᵥ S *ᵥ w ≤ (‖v‖⁻¹ • v) ⬝ᵥ S *ᵥ (‖v‖⁻¹ • v) := hmin h1
  rw [mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul] at h2
  calc w ⬝ᵥ S *ᵥ w * ‖v‖ ^ 2 ≤ ‖v‖⁻¹ * (‖v‖⁻¹ * (v ⬝ᵥ S *ᵥ v)) * ‖v‖ ^ 2 := by gcongr
    _ = v ⬝ᵥ S *ᵥ v := by field_simp

/-- the mean of `r u u'` over the first `N` -/
noncomputable def bendOf (r : ℕ → ℝ) (z : ℕ → Fin p → ℝ) (N : ℕ) : Matrix (Fin (p + 1)) (Fin (p + 1)) ℝ :=
  fun i j => meanOf (fun k => r k * withOne (z k) i * withOne (z k) j) N

lemma bendOf_eq (r : ℕ → ℝ) (z : ℕ → Fin p → ℝ) (N : ℕ) (v : Fin (p + 1) → ℝ) :
    v ⬝ᵥ bendOf r z N *ᵥ v = meanOf (fun k => r k * (withOne (z k) ⬝ᵥ v) ^ 2) N := by
  have h : ∀ k, r k * (withOne (z k) ⬝ᵥ v) ^ 2 =
      ∑ i, ∑ j, v i * v j * (r k * withOne (z k) i * withOne (z k) j) := by
    intro k
    rw [sq, dotProduct, Finset.sum_mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  simp only [h]
  rw [meanOf_sum, dotProduct]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [meanOf_sum, mulVec, dotProduct, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by rw [meanOf_mul, bendOf]; ring

lemma bends_near {A S : Matrix (Fin (p + 1)) (Fin (p + 1)) ℝ} {e : ℝ} (h : ∀ i j, |A i j - S i j| ≤ e)
    (v : Fin (p + 1) → ℝ) : v ⬝ᵥ S *ᵥ v - (p + 1) * ((p + 1) * e) * ‖v‖ ^ 2 ≤ v ⬝ᵥ A *ᵥ v := by
  have h1 : ∀ i, |((A - S) *ᵥ v) i| ≤ (p + 1) * e * ‖v‖ := fun i =>
    dot_le (fun j => (A - S) i j) v (fun j => by simpa using h i j)
  have h2 := dot_le ((A - S) *ᵥ v) v h1
  rw [dotProduct_comm, sub_mulVec, dotProduct_sub] at h2
  have h3 := (abs_le.mp h2).1
  nlinarith

/-- In the end the matrix of the sample bends at least by half of what `S` does. -/
lemma bends_at_last {r : ℕ → ℝ} {z : ℕ → Fin p → ℝ} {S : Matrix (Fin (p + 1)) (Fin (p + 1)) ℝ}
    (hS : S.PosDef) (hA : ∀ i j, Tendsto (fun N => bendOf r z N i j) atTop (𝓝 (S i j))) :
    ∃ l > 0, ∀ᶠ N in atTop, ∀ v : Fin (p + 1) → ℝ,
      l * ‖v‖ ^ 2 ≤ meanOf (fun k => r k * (withOne (z k) ⬝ᵥ v) ^ 2) N := by
  obtain ⟨l, hl, hbend⟩ := bends hS
  have he : 0 < l / 2 / ((p + 1) * (p + 1)) := by positivity
  have h1 : ∀ᶠ N in atTop, ∀ i j, |bendOf r z N i j - S i j| ≤ l / 2 / ((p + 1) * (p + 1)) := by
    rw [eventually_all]; intro i; rw [eventually_all]; intro j
    filter_upwards [(hA i j).eventually (Metric.closedBall_mem_nhds _ he)] with N hN
    simpa [Real.dist_eq] using hN
  refine ⟨l / 2, by positivity, ?_⟩
  filter_upwards [h1] with N hN v
  have h2 := bends_near hN v
  rw [bendOf_eq] at h2
  have h3 : ((p : ℝ) + 1) * ((p + 1) * (l / 2 / ((p + 1) * (p + 1)))) = l / 2 := by field_simp
  rw [h3] at h2
  linarith [hbend v]

/-! ## The solutions go to the truth -/

section arrive
variable {truth : Fin (p + 1) → ℝ} {r : ℕ → ℝ} {z : ℕ → Fin p → ℝ} {M : ℝ}
  {S : Matrix (Fin (p + 1)) (Fin (p + 1)) ℝ}

/-- In the end no covariate repeats the others, so that equation (1) has exactly one solution. -/
theorem fullRank_at_last (hS : S.PosDef)
    (hA : ∀ i j, Tendsto (fun N => bendOf r z N i j) atTop (𝓝 (S i j))) :
    ∀ᶠ N in atTop, FullRank fun k : Fin N => z k := by
  obtain ⟨l, hl, h⟩ := bends_at_last hS hA
  filter_upwards [h] with N hN v hv
  have h1 : meanOf (fun k => r k * (withOne (z k) ⬝ᵥ v) ^ 2) N = 0 := by
    rw [meanOf, Finset.sum_eq_zero, zero_div]
    intro k hk
    rw [hv ⟨k, Finset.mem_range.mp hk⟩]; ring
  have h2 := hN v
  rw [h1] at h2
  have h3 : ‖v‖ ^ 2 ≤ 0 := by nlinarith [sq_nonneg ‖v‖]
  exact norm_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp (le_antisymm h3 (sq_nonneg _)))

/-- Every solution of equation (1) goes to the truth as the sample grows. -/
theorem solutions_arrive (hr : ∀ k, 0 < r k) (hz : ∀ k i, |z k i| ≤ M) (hS : S.PosDef)
    (hA : ∀ i j, Tendsto (fun N => bendOf r z N i j) atTop (𝓝 (S i j)))
    (hg : ∀ i, Tendsto (meanOf fun k => (r k - 1) * withOne (z k) i) atTop (𝓝 0))
    {theta : ℕ → Fin (p + 1) → ℝ} (hs : ∀ᶠ N in atTop, SolvesFirst (ageOf truth r z) z N (theta N)) :
    Tendsto theta atTop (𝓝 truth) := by
  obtain ⟨l, hl, h⟩ := bends_at_last hS hA
  have hu : ∀ k i, |withOne (z k) i| ≤ max 1 M := by
    intro k i
    refine Fin.cases ?_ (fun j => ?_) i
    · simp [withOne]
    · simpa [withOne] using (hz k j).trans (le_max_right 1 M)
  set G := fun N => ∑ i, |meanOf (fun k => (r k - 1) * withOne (z k) i) N| with hG
  have hG0 : Tendsto G atTop (𝓝 0) := by
    have := tendsto_finsetSum Finset.univ fun i (_ : i ∈ Finset.univ) => (hg i).abs
    simpa using this
  have h1 : Tendsto (fun N => ((p : ℝ) + 1) * G N) atTop (𝓝 0) := by simpa using hG0.const_mul ((p : ℝ) + 1)
  have h2 : Tendsto (fun N => ((p : ℝ) + 1) * max 1 M * (((p : ℝ) + 1) * G N)) atTop (𝓝 0) := by
    simpa using h1.const_mul (((p : ℝ) + 1) * max 1 M)
  have h3 : Tendsto (fun N => ((p : ℝ) + 1) * G N / (l / 2)) atTop (𝓝 0) := by
    simpa using h1.div_const (l / 2)
  rw [tendsto_iff_norm_sub_tendsto_zero]
  refine squeeze_zero' (Eventually.of_forall fun N => norm_nonneg _) ?_ h3
  filter_upwards [h, hs, h2.eventually (gt_mem_nhds (half_pos hl))] with N hN hsN h4
  have h5 := close hr hu hN (G := G N)
    (fun i => Finset.single_le_sum (f := fun i => |meanOf (fun k => (r k - 1) * withOne (z k) i) N|)
      (fun j _ => abs_nonneg _) (Finset.mem_univ i)) hsN
  rw [le_div_iff₀ (by positivity)]
  refine le_trans ?_ h5
  gcongr
  linarith

end arrive

end Surpyval.TwoLawsSample

#print axioms Surpyval.TwoLawsSample.solutions_arrive
