import SurpyvalProofs.RegressionsByMomentsLength

/-!
# How far off the coefficients by moments are

Theorem 2 of `docs/proofs/regressions_by_moments.rst`, for the equations and the function `Q`
(`momentCost`) of `RegressionsByMomentsOneAnswer.lean`.
-/

open Real Set Filter Topology Matrix
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.RegressionsByMomentsLength

namespace Surpyval.RegressionsByMomentsHowFar

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- The slope of `Q`: the page's `g`, minus the left side of (1). -/
noncomputable def costSlope (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) :
    Fin (p + 1) → ℝ := -∑ i, (n i * (ratio x z theta i - 1)) • withOne (z i)

/-- The matrix of the second slopes of `Q`: the page's `A = ∑ n i r i u i u i'`. -/
noncomputable def bend (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) :
    Matrix (Fin (p + 1)) (Fin (p + 1)) ℝ :=
  ∑ i, (n i * ratio x z theta i) • vecMulVec (withOne (z i)) (withOne (z i))

/-- The page's `λ = √(g' A⁻¹ g)`. -/
noncomputable def lam (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) : ℝ :=
  √(costSlope n x z theta ⬝ᵥ (bend n x z theta)⁻¹ *ᵥ costSlope n x z theta)

/-- The page's `K`, the largest `√(u i' A⁻¹ u i)`. -/
noncomputable def wide (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) : ℝ :=
  ⨆ i, √(withOne (z i) ⬝ᵥ (bend n x z theta)⁻¹ *ᵥ withOne (z i))

/-- The page's `s = K λ`. -/
noncomputable def off (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) : ℝ :=
  wide n x z theta * lam n x z theta

/-- Newton's step: the page's `d = - A⁻¹ g`. -/
noncomputable def newton (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) :
    Fin (p + 1) → ℝ := -((bend n x z theta)⁻¹ *ᵥ costSlope n x z theta)

/-! ## Two inequalities in one number -/

lemma chord {d Y : ℝ} (h : |d| ≤ Y) : d ^ 2 * (1 - exp (-Y)) ≤ Y * ((1 - exp (-d)) * d) := by
  have hY : 0 ≤ Y := (abs_nonneg d).trans h
  rcases le_or_gt d 0 with hd | hd
  · have h1 := add_one_le_exp (-d)
    have h2 := add_one_le_exp (-Y)
    have h3 : d ^ 2 ≤ (1 - exp (-d)) * d := by nlinarith
    calc d ^ 2 * (1 - exp (-Y)) ≤ d ^ 2 * Y := by gcongr; linarith
      _ ≤ _ := by nlinarith
  · have hdY : d ≤ Y := (le_abs_self d).trans h
    have hY' : 0 < Y := hd.trans_le hdY
    have h0 : (0 : ℝ) ≤ 1 - d / Y := by rw [sub_nonneg, div_le_one hY']; exact hdY
    have h0' : (0 : ℝ) ≤ d / Y := by positivity
    have h1 := convexOn_exp.2 (mem_univ (0 : ℝ)) (mem_univ (-Y)) h0 h0' (by ring)
    have h2 : (1 - d / Y) • (0 : ℝ) + (d / Y) • (-Y) = -d := by
      simp only [smul_eq_mul]; field_simp; ring
    rw [h2, exp_zero] at h1
    simp only [smul_eq_mul] at h1
    have h3 : Y * exp (-d) ≤ Y - d + d * exp (-Y) := by
      have := mul_le_mul_of_nonneg_left h1 hY
      have h4 : Y * ((1 - d / Y) * 1 + d / Y * exp (-Y)) = Y - d + d * exp (-Y) := by field_simp
      linarith
    nlinarith

/-- `(e^y - 1 - y) / y^2` rises with `y`, and is lower on the other side of `0`. -/
lemma expGap_le {a s : ℝ} (h : |a| ≤ s) : expGap a * s ^ 2 ≤ (exp s - 1 - s) * a ^ 2 := by
  have hs : 0 ≤ s := (abs_nonneg a).trans h
  rcases hs.eq_or_lt with rfl | hs
  · have : a = 0 := by simpa using h
    simp [this]
  have key : ∀ y : ℝ, HasSum (fun k : ℕ => y ^ (k + 2) / (k + 2).factorial) (exp y - 1 - y) := by
    intro y
    have h1 : HasSum (fun k : ℕ => y ^ k / k.factorial) (exp y) := by
      rw [Real.exp_eq_exp_ℝ]; exact NormedSpace.expSeries_div_hasSum_exp y
    have h2 := (hasSum_nat_add_iff' 2).mpr h1
    convert h2 using 1
    simp [Finset.sum_range_succ]; ring
  have h1 := (key (-a)).mul_right (s ^ 2)
  have h2 := (key s).mul_right (a ^ 2)
  have h3 := hasSum_le (fun k => ?_) h1 h2
  · unfold expGap; linarith
  · have h4 : (-a) ^ k ≤ s ^ k := by
      calc (-a) ^ k ≤ |(-a) ^ k| := le_abs_self _
        _ = |a| ^ k := by rw [abs_pow, abs_neg]
        _ ≤ s ^ k := by gcongr
    have h5 : (-a) ^ (k + 2) * s ^ 2 ≤ s ^ (k + 2) * a ^ 2 := by
      have : 0 ≤ a ^ 2 * s ^ 2 := by positivity
      calc (-a) ^ (k + 2) * s ^ 2 = (-a) ^ k * (a ^ 2 * s ^ 2) := by ring
        _ ≤ s ^ k * (a ^ 2 * s ^ 2) := by gcongr
        _ = _ := by ring
    rw [div_mul_eq_mul_div, div_mul_eq_mul_div]
    gcongr

/-! ## The curvature -/

section
variable {n x : ι → ℝ} {z : ι → Fin p → ℝ}

/-- The square of the length of a step is a sum over the rows. -/
lemma stepSq_bend (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta v : Fin (p + 1) → ℝ) :
    stepSq (bend n x z theta) v = ∑ i, n i * ratio x z theta i * eta z v i ^ 2 := by
  rw [stepSq, bend, sum_mulVec, dotProduct_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [smul_mulVec, dotProduct_smul, vecMulVec_mulVec, dotProduct_smul]
  simp only [eta, smul_eq_mul, op_smul_eq_smul, dotProduct_comm v]
  ring

lemma bend_posDef (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (theta : Fin (p + 1) → ℝ) : (bend n x z theta).PosDef := by
  refine PosDef.of_dotProduct_mulVec_pos ?_ fun v hv => ?_
  · rw [IsHermitian, conjTranspose_eq_transpose_of_trivial, bend, transpose_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [transpose_smul, transpose_vecMulVec]
  · have h := stepSq_bend n x z theta v
    rw [stepSq] at h
    simp only [star_trivial]
    rw [h]
    obtain ⟨i, hi⟩ : ∃ i, eta z v i ≠ 0 := by
      by_contra hcon; push Not at hcon; exact hv (hR _ hcon)
    refine Finset.sum_pos' (fun j _ => ?_) ⟨i, Finset.mem_univ i, ?_⟩
    · have := hn j; have := ratio_pos hx z theta j; positivity
    · have := hn i; have := ratio_pos hx z theta i; positivity

lemma lam_sq (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (theta : Fin (p + 1) → ℝ) :
    lam n x z theta ^ 2 = slopeSq (bend n x z theta) (costSlope n x z theta) :=
  sq_sqrt (slopeSq_nonneg (bend_posDef hn hx hR theta) _)

lemma lam_nonneg (theta : Fin (p + 1) → ℝ) : 0 ≤ lam n x z theta := sqrt_nonneg _

lemma wide_nonneg (theta : Fin (p + 1) → ℝ) : 0 ≤ wide n x z theta :=
  Real.iSup_nonneg fun _ => sqrt_nonneg _

lemma off_nonneg (theta : Fin (p + 1) → ℝ) : 0 ≤ off n x z theta :=
  mul_nonneg (wide_nonneg theta) (lam_nonneg theta)

lemma slopeSq_le_wide (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (theta : Fin (p + 1) → ℝ) (i : ι) :
    slopeSq (bend n x z theta) (withOne (z i)) ≤ wide n x z theta ^ 2 := by
  have h1 : √(slopeSq (bend n x z theta) (withOne (z i))) ≤ wide n x z theta :=
    le_ciSup (f := fun i => √(slopeSq (bend n x z theta) (withOne (z i))))
      (Set.finite_range _).bddAbove i
  have h2 := slopeSq_nonneg (bend_posDef hn hx hR theta) (withOne (z i))
  calc _ = √(slopeSq (bend n x z theta) (withOne (z i))) ^ 2 := (sq_sqrt h2).symm
    _ ≤ _ := by gcongr

/-- No row moves by more than `K` times the length of a step. -/
lemma abs_eta_le (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (theta v : Fin (p + 1) → ℝ) (i : ι) :
    |eta z v i| ≤ wide n x z theta * √(stepSq (bend n x z theta) v) := by
  have hA := bend_posDef hn hx hR theta
  have h1 := sq_le hA (withOne (z i)) v
  have h2 := slopeSq_le_wide hn hx hR theta i
  refine abs_le_of_sq_le_sq ?_ (mul_nonneg (wide_nonneg theta) (sqrt_nonneg _))
  rw [mul_pow, sq_sqrt (stepSq_nonneg hA v)]
  calc eta z v i ^ 2 ≤ _ := h1
    _ ≤ _ := mul_le_mul_of_nonneg_right h2 (stepSq_nonneg hA v)

/-! ## Theorem 2 -/

lemma newton_facts (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (theta : Fin (p + 1) → ℝ) :
    stepSq (bend n x z theta) (newton n x z theta) = lam n x z theta ^ 2 ∧
      costSlope n x z theta ⬝ᵥ newton n x z theta = -lam n x z theta ^ 2 := by
  have hA := bend_posDef hn hx hR theta
  constructor
  · rw [lam_sq hn hx hR, slopeSq_eq hA, newton, stepSq, stepSq, mulVec_neg, neg_dotProduct,
      dotProduct_neg, neg_neg]
  · rw [lam_sq hn hx hR, newton, dotProduct_neg, slopeSq]

/-- What the slope of `Q` along a step `v` is at its end. -/
lemma costSlope_add (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta d v : Fin (p + 1) → ℝ) :
    costSlope n x z (theta + d) ⬝ᵥ v = costSlope n x z theta ⬝ᵥ v +
      ∑ i, n i * ratio x z theta i * (1 - exp (-eta z d i)) * eta z v i := by
  simp only [costSlope, neg_dotProduct, sum_dotProduct, smul_dotProduct, smul_eq_mul]
  rw [neg_add_eq_sub, ← Finset.sum_sub_distrib, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [ratio_add]
  change -(_ * eta z v i) = _ - _ * eta z v i
  ring

lemma length_le (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    {theta best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) (hs : off n x z theta < 1) :
    wide n x z theta * √(stepSq (bend n x z theta) (best - theta)) ≤ -log (1 - off n x z theta) := by
  set A := bend n x z theta with hAdef
  have hA : A.PosDef := bend_posDef hn hx hR theta
  set L := √(stepSq A (best - theta)) with hL
  set K := wide n x z theta with hK
  have hL0 : 0 ≤ L := sqrt_nonneg _
  have hK0 : 0 ≤ K := wide_nonneg theta
  have hlog : 0 < 1 - off n x z theta := by linarith
  rcases hL0.eq_or_lt with h0 | hL1
  · rw [← h0, mul_zero]
    have := log_nonpos hlog.le (by linarith [off_nonneg (n := n) (x := x) (z := z) theta])
    linarith
  -- the slope along the step is 0 at its end
  have h1 := costSlope_add n x z theta (best - theta) (best - theta)
  have h2 : costSlope n x z (theta + (best - theta)) = 0 := by
    rw [add_sub_cancel, costSlope, hb, neg_zero]
  rw [h2, zero_dotProduct] at h1
  have h3 : -(costSlope n x z theta ⬝ᵥ (best - theta)) ≤ lam n x z theta * L := by
    refine (neg_le_abs _).trans (abs_le_of_sq_le_sq ?_ (mul_nonneg (lam_nonneg theta) hL0))
    rw [mul_pow, lam_sq hn hx hR, hL, sq_sqrt (stepSq_nonneg hA _)]
    exact sq_le hA _ _
  have h4 : stepSq A (best - theta) * (1 - exp (-(K * L))) ≤
      K * L * ∑ i, n i * ratio x z theta i * (1 - exp (-eta z (best - theta) i)) *
        eta z (best - theta) i := by
    rw [hAdef, stepSq_bend, Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    have h5 := chord (abs_eta_le hn hx hR theta (best - theta) i)
    have h6 := mul_pos (hn i) (ratio_pos hx z theta i)
    nlinarith [mul_le_mul_of_nonneg_left h5 h6.le]
  have h7 : stepSq A (best - theta) = L ^ 2 := (sq_sqrt (stepSq_nonneg hA _)).symm
  have h8 : L ^ 2 * (1 - exp (-(K * L))) ≤ L ^ 2 * off n x z theta := by
    rw [← h7]
    refine h4.trans ?_
    have : K * L * (lam n x z theta * L) = stepSq A (best - theta) * off n x z theta := by
      rw [h7, off]; ring
    rw [← this]
    exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  have h9 : 1 - off n x z theta ≤ exp (-(K * L)) := by
    have := le_of_mul_le_mul_left h8 (by positivity)
    linarith
  have := log_le_log hlog h9
  rw [log_exp] at this
  linarith

/-- **Theorem 2** of regressions_by_moments.rst. If `s = K λ` is below `1` at `theta`, no log of a fitted
mean age is further from that of the solution than `- log (1 - s)`. -/
theorem moments_off_rows (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    {theta best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) (hs : off n x z theta < 1)
    (i : ι) : |eta z best i - eta z theta i| ≤ -log (1 - off n x z theta) := by
  rw [← eta_sub]
  exact (abs_eta_le hn hx hR theta (best - theta) i).trans (length_le hn hx hR hb hs)

/-- **Theorem 2** of regressions_by_moments.rst, as factors: each fitted mean age is right to within a
factor `1 / (1 - s)`. -/
theorem moments_off_factor (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    {theta best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) (hs : off n x z theta < 1)
    (i : ι) : exp (eta z best i) ≤ exp (eta z theta i) * (1 / (1 - off n x z theta)) ∧
      exp (eta z theta i) ≤ exp (eta z best i) * (1 / (1 - off n x z theta)) := by
  have h1 := abs_le.mp (moments_off_rows hn hx hR hb hs i)
  have h2 : 0 < 1 - off n x z theta := by linarith
  have h3 : 1 / (1 - off n x z theta) = exp (-log (1 - off n x z theta)) := by
    rw [exp_neg, exp_log h2, one_div]
  rw [h3, ← exp_add, ← exp_add, exp_le_exp, exp_le_exp]
  constructor <;> linarith

/-- **Theorem 2** of regressions_by_moments.rst, the distance: in the length `|v|_A` the solution is no
further than `- log (1 - s) / K`. -/
theorem moments_off_length (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    {theta best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) (hs : off n x z theta < 1) :
    √((best - theta) ⬝ᵥ bend n x z theta *ᵥ (best - theta)) ≤
      -log (1 - off n x z theta) / wide n x z theta := by
  have hA := bend_posDef hn hx hR theta
  -- `K` is above `0`, as a row that is not `0` has a length
  have hK : 0 < wide n x z theta := by
    obtain ⟨i, hi⟩ : ∃ i, eta z (Pi.single 0 1) i ≠ 0 := by
      by_contra hcon; push Not at hcon
      have := congrFun (hR _ hcon) 0
      simp at this
    have h1 := (abs_pos.mpr hi).trans_le (abs_eta_le hn hx hR theta (Pi.single 0 1) i)
    exact pos_of_mul_pos_left h1 (sqrt_nonneg _)
  rw [le_div_iff₀ hK, mul_comm]
  exact length_le hn hx hR hb hs

end

end Surpyval.RegressionsByMomentsHowFar

#print axioms Surpyval.RegressionsByMomentsHowFar.moments_off_rows
#print axioms Surpyval.RegressionsByMomentsHowFar.moments_off_factor
#print axioms Surpyval.RegressionsByMomentsHowFar.moments_off_length
