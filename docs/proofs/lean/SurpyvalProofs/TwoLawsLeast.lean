import SurpyvalProofs.RegressionsByMomentsShape

/-!
# The coefficients from the logs of the ages

`docs/proofs/regressions_by_moments_two_laws.rst`, "From the logs": the coefficients that make the sum of
`n (log x - u θ)²` least. There is exactly one such answer, that of one linear system.
-/

open Real Set Filter Topology Matrix
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.RegressionsByMomentsShape

namespace Surpyval.TwoLawsLeast

variable {ι : Type*} [Fintype ι] {p : ℕ} {n x : ι → ℝ} {z : ι → Fin p → ℝ}

/-- The sum of the squares of the logs of the ages about their fitted means. -/
noncomputable def squares (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) : ℝ :=
  ∑ i, n i * (log (x i) - eta z theta i) ^ 2

/-- `theta` makes it least. -/
def IsLeast (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) : Prop :=
  ∀ v, squares n x z theta ≤ squares n x z v

/-- the linear system -/
def SolvesLogs (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) : Prop :=
  ∀ j, ∑ i, n i * (log (x i) - eta z theta i) * withOne (z i) j = 0

lemma squares_add (theta v : Fin (p + 1) → ℝ) : squares n x z (theta + v) = squares n x z theta -
    2 * ∑ j, v j * ∑ i, n i * (log (x i) - eta z theta i) * withOne (z i) j + ∑ i, n i * eta z v i ^ 2 := by
  have h1 : ∑ j, v j * ∑ i, n i * (log (x i) - eta z theta i) * withOne (z i) j =
      ∑ i, n i * (log (x i) - eta z theta i) * eta z v i := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [eta, dotProduct, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [h1, squares, squares, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by rw [eta_add]; ring

lemma least_iff (hn : ∀ i, 0 < n i) (theta : Fin (p + 1) → ℝ) :
    IsLeast n x z theta ↔ SolvesLogs n x z theta := by
  constructor
  · intro h j
    set g := ∑ i, n i * (log (x i) - eta z theta i) * withOne (z i) j with hg
    set q := ∑ i, n i * withOne (z i) j ^ 2 with hq
    have hq0 : 0 ≤ q := Finset.sum_nonneg fun i _ => by have := hn i; positivity
    have key : ∀ t : ℝ, 0 ≤ -(2 * (t * g)) + t ^ 2 * q := by
      intro t
      have h1 := h (theta + Pi.single j t)
      rw [squares_add] at h1
      have h2 : ∑ k, (Pi.single j t : Fin (p + 1) → ℝ) k *
          ∑ i, n i * (log (x i) - eta z theta i) * withOne (z i) k = t * g := by
        rw [Finset.sum_eq_single j (fun k _ hk => by simp [hk]) (by simp)]; simp [hg]
      have h3 : ∑ i, n i * eta z (Pi.single j t) i ^ 2 = t ^ 2 * q := by
        rw [hq, Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => by simp [eta]; ring
      rw [h2, h3] at h1; linarith
    by_contra hg0
    have hg2 : 0 < g ^ 2 := by positivity
    have h4 := key (g / (q + 1))
    have h5 : -(2 * (g / (q + 1) * g)) + (g / (q + 1)) ^ 2 * q = -(g ^ 2 * (q + 2)) / (q + 1) ^ 2 := by
      field_simp; ring
    rw [h5] at h4
    have h6 : -(g ^ 2 * (q + 2)) / (q + 1) ^ 2 < 0 :=
      div_neg_of_neg_of_pos (neg_neg_of_pos (by positivity)) (by positivity)
    linarith
  · intro h v
    have h1 := squares_add (n := n) (x := x) (z := z) theta (v - theta)
    rw [add_sub_cancel, Finset.sum_eq_zero fun j _ => by rw [h j, mul_zero]] at h1
    rw [h1]
    have : 0 ≤ ∑ i, n i * eta z (v - theta) i ^ 2 :=
      Finset.sum_nonneg fun i _ => by have := hn i; positivity
    linarith

lemma least_unique (hn : ∀ i, 0 < n i) (hR : FullRank z) {a b : Fin (p + 1) → ℝ} (ha : IsLeast n x z a)
    (hb : IsLeast n x z b) : a = b := by
  have h1 := squares_add (n := n) (x := x) (z := z) a (b - a)
  rw [add_sub_cancel, Finset.sum_eq_zero fun j _ => by rw [(least_iff hn a).mp ha j, mul_zero]] at h1
  have h2 : ∑ i, n i * eta z (b - a) i ^ 2 = 0 := by linarith [ha b, hb a]
  rw [Finset.sum_eq_zero_iff_of_nonneg fun i _ => by have := hn i; positivity] at h2
  have h3 := hR (b - a) fun i => by
    have := h2 i (Finset.mem_univ i)
    rw [mul_eq_zero, or_iff_right (hn i).ne', sq_eq_zero_iff] at this
    exact this
  exact (sub_eq_zero.mp h3).symm

/-- Least squares has exactly one answer. -/
theorem two_laws_one_least (hn : ∀ i, 0 < n i) (hR : FullRank z) : ∃! theta, IsLeast n x z theta := by
  -- the linear map from the coefficients to the left side of the system has no kernel
  let f : (Fin (p + 1) → ℝ) →ₗ[ℝ] (Fin (p + 1) → ℝ) :=
    { toFun := fun v j => ∑ i, n i * eta z v i * withOne (z i) j
      map_add' := fun a b => by
        funext j; simp only [eta_add, Pi.add_apply, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun i _ => by ring
      map_smul' := fun t a => by
        funext j; simp only [eta_smul, Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => by ring }
  have hinj : Function.Injective f := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    intro v hv
    have h1 : ∑ i, n i * eta z v i ^ 2 = 0 := by
      have h2 : ∑ i, n i * eta z v i ^ 2 = ∑ j, v j * f v j := by
        show _ = ∑ j, v j * ∑ i, n i * eta z v i * withOne (z i) j
        simp only [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => ?_
        have h3 : eta z v i = ∑ j, withOne (z i) j * v j := rfl
        calc n i * eta z v i ^ 2 = n i * eta z v i * ∑ j, withOne (z i) j * v j := by rw [← h3]; ring
          _ = _ := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
      rw [h2, hv]; simp
    rw [Finset.sum_eq_zero_iff_of_nonneg fun i _ => by have := hn i; positivity] at h1
    refine hR v fun i => ?_
    have := h1 i (Finset.mem_univ i)
    rw [mul_eq_zero, or_iff_right (hn i).ne', sq_eq_zero_iff] at this
    exact this
  obtain ⟨theta, htheta⟩ := (LinearMap.injective_iff_surjective.mp hinj)
    fun j => ∑ i, n i * log (x i) * withOne (z i) j
  have hs : IsLeast n x z theta := (least_iff hn theta).mpr fun j => by
    have := congrFun htheta j
    change ∑ i, n i * eta z theta i * withOne (z i) j = _ at this
    simp only [mul_sub, sub_mul, Finset.sum_sub_distrib, this, sub_self]
  exact ⟨theta, hs, fun v hv => least_unique hn hR hv hs⟩

/-- If the covariates explain every age, so does the answer from the logs. -/
lemma least_explained (hn : ∀ i, 0 < n i) {theta : Fin (p + 1) → ℝ} (h : IsLeast n x z theta)
    (hexp : Explained x z) : ∀ i, log (x i) = eta z theta i := by
  obtain ⟨v, hv⟩ := hexp
  have h1 : squares n x z v = 0 := Finset.sum_eq_zero fun i _ => by rw [hv i]; simp
  have h2 := h v
  rw [h1] at h2
  have h3 : squares n x z theta = 0 :=
    le_antisymm h2 (Finset.sum_nonneg fun i _ => by have := hn i; positivity)
  rw [squares, Finset.sum_eq_zero_iff_of_nonneg fun i _ => by have := hn i; positivity] at h3
  intro i
  have := h3 i (Finset.mem_univ i)
  rw [mul_eq_zero, or_iff_right (hn i).ne', sq_eq_zero_iff] at this
  linarith

end Surpyval.TwoLawsLeast

#print axioms Surpyval.TwoLawsLeast.two_laws_one_least
