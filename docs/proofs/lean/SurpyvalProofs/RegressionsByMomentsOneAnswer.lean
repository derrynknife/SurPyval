import Mathlib

/-!
# The coefficients of an accelerated life by moments: one answer

Theorem 1 of `docs/proofs/regressions_by_moments.rst`. There are `n i` units that failed at the known age
`x i > 0` with the covariates `z i`; `n i` need not be whole. The fitted log of the mean age is
`eta z theta i = theta 0 + theta 1 * z i 1 + ...`, and the coefficients by moments are the `theta` with
`∑ n i (x i e^(-eta i) - 1) u i = 0`, where `u i = (1, z i)`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsByMomentsOneAnswer

variable {ι : Type*} {p : ℕ}

/-- The covariates of a unit with a `1` before them: the page's `u i`. -/
def withOne (z : Fin p → ℝ) : Fin (p + 1) → ℝ := Fin.cons 1 z

/-- The log of the fitted mean age of the row `i`: the page's `η i = u i ⬝ᵥ θ`. -/
def eta (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) (i : ι) : ℝ := withOne (z i) ⬝ᵥ theta

/-- The age over its fitted mean: the page's `r i`. -/
noncomputable def ratio (x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) (i : ι) : ℝ :=
  x i * exp (-eta z theta i)

/-- The condition (R): no mix of `1` and the covariates is `0` at every row, but the mix with every
factor `0`. -/
def FullRank (z : ι → Fin p → ℝ) : Prop :=
  ∀ v : Fin (p + 1) → ℝ, (∀ i, withOne (z i) ⬝ᵥ v = 0) → v = 0

/-- Equation (1) of the page. -/
def SolvesMoments [Fintype ι] (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) : Prop :=
  ∑ i, (n i * (ratio x z theta i - 1)) • withOne (z i) = 0

/-- The page's `Q`. -/
noncomputable def momentCost [Fintype ι] (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) : ℝ :=
  ∑ i, n i * (ratio x z theta i + eta z theta i)

/-! ## One number -/

/-- `e^(-a) - 1 + a`, which is `0` at `0` and above `0` elsewhere: the page's `φ`. -/
noncomputable def expGap (a : ℝ) : ℝ := exp (-a) - 1 + a

lemma expGap_nonneg (a : ℝ) : 0 ≤ expGap a := by
  have := add_one_le_exp (-a); unfold expGap; linarith

lemma expGap_pos {a : ℝ} (ha : a ≠ 0) : 0 < expGap a := by
  have := add_one_lt_exp (neg_ne_zero.mpr ha); unfold expGap; linarith

lemma hasDerivAt_expGap (a : ℝ) : HasDerivAt expGap (1 - exp (-a)) a := by
  have h1 : HasDerivAt (fun t : ℝ => exp (-t)) (exp (-a) * -1) a := (hasDerivAt_neg a).exp
  have h2 : HasDerivAt (fun t : ℝ => exp (-t) - 1 + t) (exp (-a) * -1 + 1) a :=
    (h1.sub_const 1).fun_add (hasDerivAt_id' a)
  exact h2.congr_deriv (by ring)

lemma abs_le_row {x : ℝ} (hx : 0 < x) (e : ℝ) :
    |e| - |2 + 2 * log (x / 2)| ≤ x * exp (-e) + e := by
  have h1 : 0 ≤ x * exp (-e) := by positivity
  have h2 : x * exp (-e) = 2 * exp (-e + log (x / 2)) := by
    rw [exp_add, exp_log (by positivity)]; ring
  have h3 := add_one_le_exp (-e + log (x / 2))
  have h4 := neg_abs_le (2 + 2 * log (x / 2))
  rcases abs_cases e with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h]
  · linarith [abs_nonneg (2 + 2 * log (x / 2))]
  · linarith

/-! ## The rows together -/

lemma eta_add (z : ι → Fin p → ℝ) (a b : Fin (p + 1) → ℝ) (i : ι) :
    eta z (a + b) i = eta z a i + eta z b i := dotProduct_add _ _ _

lemma eta_smul (z : ι → Fin p → ℝ) (t : ℝ) (a : Fin (p + 1) → ℝ) (i : ι) :
    eta z (t • a) i = t * eta z a i := by simp [eta, dotProduct_smul]

lemma eta_sub (z : ι → Fin p → ℝ) (a b : Fin (p + 1) → ℝ) (i : ι) :
    eta z (a - b) i = eta z a i - eta z b i := dotProduct_sub _ _ _

lemma eta_zero (z : ι → Fin p → ℝ) (i : ι) : eta z 0 i = 0 := dotProduct_zero _

lemma continuous_eta (z : ι → Fin p → ℝ) (i : ι) : Continuous fun theta => eta z theta i := by
  unfold eta dotProduct; fun_prop

lemma ratio_pos {x : ι → ℝ} (hx : ∀ i, 0 < x i) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ)
    (i : ι) : 0 < ratio x z theta i := mul_pos (hx i) (exp_pos _)

/-- The ratio after a step `v`. -/
lemma ratio_add (x : ι → ℝ) (z : ι → Fin p → ℝ) (theta v : Fin (p + 1) → ℝ) (i : ι) :
    ratio x z (theta + v) i = ratio x z theta i * exp (-eta z v i) := by
  rw [ratio, ratio, eta_add, neg_add, exp_add]; ring

variable [Fintype ι]

lemma continuous_momentCost (n x : ι → ℝ) (z : ι → Fin p → ℝ) :
    Continuous (momentCost n x z) := by
  unfold momentCost ratio
  have := continuous_eta z
  fun_prop

/-- What a step `v` adds to `Q`: a part that is the slope, and a part that is not below `0`. -/
lemma momentCost_add (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta v : Fin (p + 1) → ℝ) :
    momentCost n x z (theta + v) = momentCost n x z theta
      - (∑ i, (n i * (ratio x z theta i - 1)) • withOne (z i)) ⬝ᵥ v
      + ∑ i, n i * ratio x z theta i * expGap (eta z v i) := by
  rw [sum_dotProduct, momentCost, momentCost, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [ratio_add, eta_add, smul_dotProduct, expGap, smul_eq_mul]
  change _ = _ - n i * (ratio x z theta i - 1) * eta z v i + _
  ring

/-- A solution of (1) is below every other place. -/
lemma lt_of_solves {n x : ι → ℝ} {z : ι → Fin p → ℝ} (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i)
    (hR : FullRank z) {theta : Fin (p + 1) → ℝ} (h : SolvesMoments n x z theta)
    {other : Fin (p + 1) → ℝ} (hne : other ≠ theta) :
    momentCost n x z theta < momentCost n x z other := by
  have hv : other - theta ≠ 0 := sub_ne_zero.mpr hne
  obtain ⟨i, hi⟩ : ∃ i, eta z (other - theta) i ≠ 0 := by
    by_contra hcon; push Not at hcon; exact hv (hR _ hcon)
  have h1 := momentCost_add n x z theta (other - theta)
  rw [h, zero_dotProduct, add_sub_cancel, sub_zero] at h1
  rw [h1, lt_add_iff_pos_right]
  refine Finset.sum_pos' (fun j _ => ?_) ⟨i, Finset.mem_univ i, ?_⟩
  · exact mul_nonneg (mul_pos (hn j) (ratio_pos hx z theta j)).le (expGap_nonneg _)
  · exact mul_pos (mul_pos (hn i) (ratio_pos hx z theta i)) (expGap_pos hi)

/-- **Theorem 1** of regressions_by_moments.rst, strictly convex: `Q` is strictly convex. -/
theorem moments_strictly_convex {n x : ι → ℝ} {z : ι → Fin p → ℝ} (hn : ∀ i, 0 < n i)
    (hx : ∀ i, 0 < x i) (hR : FullRank z) : StrictConvexOn ℝ univ (momentCost n x z) := by
  refine ⟨convex_univ, fun a _ b _ hab s t hs ht hst => ?_⟩
  obtain ⟨i, hi⟩ : ∃ i, eta z (a - b) i ≠ 0 := by
    by_contra hcon; push Not at hcon; exact sub_ne_zero.mpr hab (hR _ hcon)
  have key : ∀ j, n j * (ratio x z (s • a + t • b) j + eta z (s • a + t • b) j) ≤
      s * (n j * (ratio x z a j + eta z a j)) + t * (n j * (ratio x z b j + eta z b j)) ∧
      (eta z (a - b) j ≠ 0 → n j * (ratio x z (s • a + t • b) j + eta z (s • a + t • b) j) <
      s * (n j * (ratio x z a j + eta z a j)) + t * (n j * (ratio x z b j + eta z b j))) := by
    intro j
    have e1 : eta z (s • a + t • b) j = s * eta z a j + t * eta z b j := by
      rw [eta_add, eta_smul, eta_smul]
    have e2 : -(s * eta z a j + t * eta z b j) = s • (-eta z a j) + t • (-eta z b j) := by
      simp only [smul_eq_mul]; ring
    have hpos := mul_pos (hn j) (hx j)
    constructor
    · have := convexOn_exp.2 (mem_univ (-eta z a j)) (mem_univ (-eta z b j)) hs.le ht.le hst
      simp only [ratio, e1]; rw [e2]; simp only [smul_eq_mul] at this ⊢
      nlinarith [mul_le_mul_of_nonneg_left this hpos.le]
    · intro hne
      have hne' : -eta z a j ≠ -eta z b j := by
        rw [eta_sub] at hne; intro h; apply hne; linarith
      have := strictConvexOn_exp.2 (mem_univ (-eta z a j)) (mem_univ (-eta z b j)) hne' hs ht hst
      simp only [ratio, e1]; rw [e2]; simp only [smul_eq_mul] at this ⊢
      nlinarith [mul_lt_mul_of_pos_left this hpos]
  simp only [momentCost, smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_lt_sum (fun j _ => (key j).1) ⟨i, Finset.mem_univ i, (key i).2 hi⟩

/-- `Q` leaves every bound where `theta` does. -/
lemma tendsto_momentCost {n x : ι → ℝ} {z : ι → Fin p → ℝ} (hn : ∀ i, 0 < n i)
    (hx : ∀ i, 0 < x i) (hR : FullRank z) :
    Tendsto (momentCost n x z) (cocompact (Fin (p + 1) → ℝ)) atTop := by
  let f : (Fin (p + 1) → ℝ) →ₗ[ℝ] (ι → ℝ) :=
    { toFun := fun theta i => eta z theta i
      map_add' := fun a b => funext fun i => eta_add z a b i
      map_smul' := fun t a => funext fun i => eta_smul z t a i }
  have hker : LinearMap.ker f = ⊥ :=
    LinearMap.ker_eq_bot'.mpr fun v hv => hR v fun i => congrFun hv i
  obtain ⟨K, hK, hanti⟩ := f.exists_antilipschitzWith hker
  have hK' : (0 : ℝ) < K := by exact_mod_cast hK
  have hbound : ∀ theta, ‖theta‖ ≤ K * ‖f theta‖ := fun theta => by
    simpa using hanti.le_mul_dist theta 0
  -- the least weight
  obtain ⟨m, hm, hmn⟩ : ∃ m : ℝ, 0 < m ∧ ∀ i, m ≤ n i := by
    cases isEmpty_or_nonempty ι with
    | inl h => exact ⟨1, one_pos, fun i => h.elim i⟩
    | inr h =>
      obtain ⟨i, hi⟩ := Finite.exists_min n
      exact ⟨n i, hn i, hi⟩
  set C := ∑ i, n i * |2 + 2 * log (x i / 2)| with hC
  have hlow : ∀ theta, m / K * ‖theta‖ - C ≤ momentCost n x z theta := by
    intro theta
    have h1 : ‖f theta‖ ≤ ∑ i, |eta z theta i| := by
      refine (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun i _ => abs_nonneg _)).mpr fun i => ?_
      exact Finset.single_le_sum (f := fun i => |eta z theta i|) (fun j _ => abs_nonneg _)
        (Finset.mem_univ i)
    have h2 : m * ∑ i, |eta z theta i| - C ≤ momentCost n x z theta := by
      rw [Finset.mul_sum, hC, ← Finset.sum_sub_distrib]
      refine Finset.sum_le_sum fun i _ => ?_
      have := mul_le_mul_of_nonneg_left (abs_le_row (hx i) (eta z theta i)) (hn i).le
      have h3 := mul_le_mul_of_nonneg_right (hmn i) (abs_nonneg (eta z theta i))
      unfold ratio; linarith
    have h3 : m / K * ‖theta‖ ≤ m * ∑ i, |eta z theta i| := by
      calc m / K * ‖theta‖ ≤ m / K * (K * ‖f theta‖) := by gcongr; exact hbound theta
        _ = m * ‖f theta‖ := by field_simp
        _ ≤ _ := by gcongr
    linarith
  refine tendsto_atTop_mono hlow ?_
  exact tendsto_atTop_add_const_right _ _
    ((tendsto_norm_cocompact_atTop).const_mul_atTop (by positivity))

/-- **Theorem 1** of regressions_by_moments.rst, without limit: `Q` rises without limit in every
direction. -/
theorem moments_rise {n x : ι → ℝ} {z : ι → Fin p → ℝ} (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i)
    (hR : FullRank z) (theta : Fin (p + 1) → ℝ) {v : Fin (p + 1) → ℝ} (hv : v ≠ 0) :
    Tendsto (fun t : ℝ => momentCost n x z (theta + t • v)) atTop atTop := by
  refine (tendsto_momentCost hn hx hR).comp ?_
  rw [← Metric.cobounded_eq_cocompact, ← tendsto_norm_atTop_iff_cobounded]
  have hv' : 0 < ‖v‖ := norm_pos_iff.mpr hv
  refine tendsto_atTop_mono (f := fun t : ℝ => t * ‖v‖ - ‖theta‖) (fun t => ?_)
    (tendsto_atTop_add_const_right _ _ (tendsto_id.atTop_mul_const hv'))
  have h1 : t * ‖v‖ ≤ ‖t • v‖ := by rw [norm_smul]; gcongr; exact le_abs_self t
  have h2 := norm_sub_norm_le (t • v) (-theta)
  rw [norm_neg, sub_neg_eq_add, add_comm (t • v)] at h2
  linarith

/-- A line through `0` that is nowhere above a sum of gaps is level. -/
lemma slope_eq_zero (a b : ι → ℝ) (c : ℝ) (h : ∀ t : ℝ, t * c ≤ ∑ i, a i * expGap (t * b i)) :
    c = 0 := by
  have hd : HasDerivAt (fun t : ℝ => ∑ i, a i * expGap (t * b i) - t * c) (-c) 0 := by
    have hs : ∀ i, HasDerivAt (fun t : ℝ => a i * expGap (t * b i)) 0 0 := by
      intro i
      have h1 : HasDerivAt (fun t : ℝ => t * b i) (b i) 0 := by
        simpa using (hasDerivAt_id' (0 : ℝ)).mul_const (b i)
      have h2 : HasDerivAt expGap 0 (0 * b i) := by simpa using hasDerivAt_expGap (0 * b i)
      have h4 : HasDerivAt (fun t : ℝ => expGap (t * b i)) (0 * b i) 0 :=
        HasDerivAt.comp (h₂ := expGap) (h := fun t : ℝ => t * b i) (0 : ℝ) h2 h1
      exact (h4.const_mul (a i)).congr_deriv (by ring)
    have h3 := (HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => hs i).fun_sub
      ((hasDerivAt_id' (0 : ℝ)).mul_const c)
    exact h3.congr_deriv (by simp)
  have hmin : IsLocalMin (fun t : ℝ => ∑ i, a i * expGap (t * b i) - t * c) 0 :=
    Filter.Eventually.of_forall fun t => by simpa [expGap] using h t
  linarith [hmin.hasDerivAt_eq_zero hd]

/-- Where `Q` is lowest, its slope is `0`. -/
lemma solves_of_lowest {n x : ι → ℝ} {z : ι → Fin p → ℝ} {theta : Fin (p + 1) → ℝ}
    (h : ∀ other, momentCost n x z theta ≤ momentCost n x z other) : SolvesMoments n x z theta := by
  obtain ⟨g, hg⟩ : ∃ g, g = ∑ i, (n i * (ratio x z theta i - 1)) • withOne (z i) := ⟨_, rfl⟩
  have hgg : g ⬝ᵥ g = 0 := by
    refine slope_eq_zero (fun i => n i * ratio x z theta i) (eta z g) _ fun t => ?_
    have h1 := momentCost_add n x z theta (t • g)
    rw [← hg, dotProduct_smul, smul_eq_mul] at h1
    simp only [eta_smul] at h1
    linarith [h (theta + t • g)]
  rw [SolvesMoments, ← hg]
  exact dotProduct_self_eq_zero.mp hgg

/-- **Theorem 1** of regressions_by_moments.rst. The solutions of (1) are the lowest points of `Q`. -/
theorem moments_iff_lowest {n x : ι → ℝ} {z : ι → Fin p → ℝ} (hn : ∀ i, 0 < n i)
    (hx : ∀ i, 0 < x i) (hR : FullRank z) (theta : Fin (p + 1) → ℝ) :
    SolvesMoments n x z theta ↔ ∀ other, momentCost n x z theta ≤ momentCost n x z other := by
  refine ⟨fun h other => ?_, solves_of_lowest⟩
  by_cases heq : other = theta
  · rw [heq]
  · exact (lt_of_solves hn hx hR h heq).le

/-- **Theorem 1** of regressions_by_moments.rst. Equation (1) has exactly one solution. -/
theorem moments_one_answer {n x : ι → ℝ} {z : ι → Fin p → ℝ} (hn : ∀ i, 0 < n i)
    (hx : ∀ i, 0 < x i) (hR : FullRank z) : ∃! theta, SolvesMoments n x z theta := by
  obtain ⟨theta, h⟩ := (continuous_momentCost n x z).exists_forall_le (tendsto_momentCost hn hx hR)
  refine ⟨theta, solves_of_lowest h, fun other ho => ?_⟩
  by_contra hne
  exact absurd (lt_of_solves hn hx hR ho (Ne.symm hne)) (not_lt.mpr (h other))

end Surpyval.RegressionsByMomentsOneAnswer

#print axioms Surpyval.RegressionsByMomentsOneAnswer.moments_strictly_convex
#print axioms Surpyval.RegressionsByMomentsOneAnswer.moments_rise
#print axioms Surpyval.RegressionsByMomentsOneAnswer.moments_iff_lowest
#print axioms Surpyval.RegressionsByMomentsOneAnswer.moments_one_answer
