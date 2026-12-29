import SurpyvalProofs.OtherMeasuresRankLoss

/-!
# The fit in hand by `RankAFT`

`docs/proofs/other_measures.rst`, Theorem 21: how far the smoothed Gehan loss can be below its value at a point, from the slope and the second
derivative there.
-/

open Real Set Filter Topology MeasureTheory InnerProductSpace
open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit Surpyval.OtherMeasuresRankLoss

namespace Surpyval.OtherMeasuresRankCeiling

/-! ## One pair -/

/-- "The log of `φ` changes by less than `1/490`": near `q` the density is at least `φ(q) (1 - 1/490)`. -/
lemma phi_near {q t kap : ℝ} (hk0 : 0 ≤ kap) (hk : kap ≤ 25 / 1000000) (hq : |q| * kap ≤ 1 / 1000) (ht : |t - q| ≤ 2 * kap) :
    phi q * (1 - 1 / 490) ≤ phi t := by
  rw [phi_eq, phi_eq, div_mul_eq_mul_div]
  refine div_le_div_of_nonneg_right ?_ (sqrt_nonneg _)
  have h1 : exp (-t ^ 2 / 2) = exp (-q ^ 2 / 2) * exp ((q ^ 2 - t ^ 2) / 2) := by rw [← exp_add]; congr 1; ring
  rw [h1]
  refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
  have h2 : |q ^ 2 - t ^ 2| ≤ 2 * kap * (2 * |q| + 2 * kap) := by
    have h3 : q ^ 2 - t ^ 2 = -((t - q) * (2 * q + (t - q))) := by ring
    rw [h3, abs_neg, abs_mul]
    refine mul_le_mul ht ((abs_add_le _ _).trans (add_le_add ?_ ht)) (abs_nonneg _) (by linarith)
    rw [abs_mul, abs_two]
  have h4 := (abs_le.mp h2).1
  have h5 := add_one_le_exp ((q ^ 2 - t ^ 2) / 2)
  nlinarith [mul_nonneg hk0 (abs_nonneg q), mul_le_mul hk hk hk0 (by norm_num : (0 : ℝ) ≤ 25 / 1000000)]

/-- The slope `λ = Φ(q) + φ(q) s` is that of the tangent at some `q'` near `q`, and this tangent is below `ψ` at `q` by at most
`φ(q) s² / (2 (1 - 1/490))`. -/
lemma tangent_near {q s kap : ℝ} (hk0 : 0 ≤ kap) (hk : kap ≤ 25 / 1000000) (hq : |q| * kap ≤ 1 / 1000) (hs : |s| ≤ kap) :
    ∃ q', Phi q' = Phi q + phi q * s ∧ psi q - (psi q' + Phi q' * (q - q')) ≤ phi q * s ^ 2 / (2 * (1 - 1 / 490)) := by
  have hphi := normal.phi_pos q
  set m := phi q * (1 - 1 / 490) with hm
  have hm0 : 0 < m := by have : (0 : ℝ) < 1 - 1 / 490 := by norm_num
                         exact mul_pos hphi this
  have hcont : Continuous Phi := continuous_iff_continuousAt.mpr fun w => (normal.hasDerivAt_F w).continuousAt
  -- how fast `Φ` moves near `q`
  have hgrow : ∀ a b, |a - q| ≤ 2 * kap → |b - q| ≤ 2 * kap → a ≤ b → m * (b - a) ≤ Phi b - Phi a := fun a b ha hb hab => by
    have hd : ∀ x, HasDerivAt (fun x => Phi x - m * x) (phi x - m) x := fun x =>
      ((normal.hasDerivAt_F x).sub ((hasDerivAt_id x).const_mul m)).congr_deriv (by simp [phi])
    have : MonotoneOn (fun x => Phi x - m * x) (Icc a b) := monotoneOn_of_deriv_nonneg (convex_Icc _ _)
      (fun x _ => (hd x).continuousAt.continuousWithinAt) (fun x _ => (hd x).differentiableAt.differentiableWithinAt) fun x hx => by
        rw [(hd x).deriv]
        have hx' := interior_subset hx
        refine sub_nonneg.mpr (phi_near hk0 hk hq ?_)
        rw [abs_le] at ha hb ⊢; constructor <;> linarith [hx'.1, hx'.2]
    have := this (left_mem_Icc.mpr hab) (right_mem_Icc.mpr hab) hab
    simp only at this; linarith
  have h2m : phi q * kap ≤ m * (2 * kap) := by rw [hm]; nlinarith [mul_nonneg hphi.le hk0]
  have hs' := abs_le.mp hs
  -- where the slope is reached
  obtain ⟨q', hq', hPhi⟩ : ∃ q' ∈ Icc (q - 2 * kap) (q + 2 * kap), Phi q' = Phi q + phi q * s := by
    have h1 := hgrow (q - 2 * kap) q (by rw [abs_le]; constructor <;> linarith) (by simp; exact hk0) (by linarith)
    have h2 := hgrow q (q + 2 * kap) (by simp; exact hk0) (by rw [abs_le]; constructor <;> linarith) (by linarith)
    have h3 : phi q * s ≤ phi q * kap := mul_le_mul_of_nonneg_left hs'.2 hphi.le
    have h4 : phi q * -kap ≤ phi q * s := mul_le_mul_of_nonneg_left hs'.1 hphi.le
    exact intermediate_value_Icc (by linarith) hcont.continuousOn ⟨by linarith, by linarith⟩
  refine ⟨q', hPhi, ?_⟩
  have hnear : ∀ x ∈ uIcc q q', |x - q| ≤ 2 * kap := fun x hx => by
    rw [abs_le]
    rcases le_total q q' with h | h
    · rw [uIcc_of_le h] at hx; constructor <;> linarith [hx.1, hx.2, hq'.2]
    · rw [uIcc_of_ge h] at hx; constructor <;> linarith [hx.1, hx.2, hq'.1]
  -- the gap less its bound, as `q` moves from `q'`
  set lam := Phi q' with hlam
  let H : ℝ → ℝ := fun x => (lam - Phi x) ^ 2 / (2 * m) - (psi x - (psi q' + lam * (x - q')))
  have hH : ∀ x, HasDerivAt H ((lam - Phi x) * (1 - phi x / m)) x := fun x => by
    have h1 := (((normal.hasDerivAt_F x).const_sub lam).pow 2).div_const (2 * m)
    have h2 := (psi_deriv x).sub ((((hasDerivAt_id x).sub_const q').const_mul lam).const_add (psi q'))
    refine (h1.sub h2).congr_deriv ?_
    simp only [phi]; field_simp; ring
  have hH0 : H q' = 0 := by simp only [H, ← hlam]; ring
  have hge : 0 ≤ H q := by
    have hfac : ∀ x ∈ uIcc q q', 1 - phi x / m ≤ 0 := fun x hx => by
      rw [sub_nonpos, one_le_div hm0]; exact phi_near hk0 hk hq (hnear x hx)
    have hmono := normal.F_strictMono.monotone
    rw [← hH0]
    rcases le_total q q' with h | h
    · refine antitoneOn_of_deriv_nonpos (convex_Icc q q') (fun x _ => (hH x).continuousAt.continuousWithinAt)
        (fun x _ => (hH x).differentiableAt.differentiableWithinAt) (fun x hx => ?_) (left_mem_Icc.mpr h) (right_mem_Icc.mpr h) h
      have hx' := interior_subset hx
      rw [(hH x).deriv]
      exact mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr (hmono hx'.2)) (hfac x (by rw [uIcc_of_le h]; exact hx'))
    · refine monotoneOn_of_deriv_nonneg (convex_Icc q' q) (fun x _ => (hH x).continuousAt.continuousWithinAt)
        (fun x _ => (hH x).differentiableAt.differentiableWithinAt) (fun x hx => ?_) (left_mem_Icc.mpr h) (right_mem_Icc.mpr h) h
      have hx' := interior_subset hx
      rw [(hH x).deriv]
      exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr (hmono hx'.1)) (hfac x (by rw [uIcc_of_ge h]; exact hx'))
  have h5 : (lam - Phi q) ^ 2 / (2 * m) = phi q * s ^ 2 / (2 * (1 - 1 / 490)) := by
    rw [hPhi, hm]; have := hphi.ne'; field_simp; ring
  simp only [H] at hge
  rw [h5] at hge; linarith

/-! ## Theorem 21 -/

variable {ι : Type*} [Fintype ι] {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (D : Pairs ι E)

/-- `U`, the slope of the loss: `∑ a Φ(d / r) (Z_i - Z_j)` -/
noncomputable def slope (g : E) : E := ∑ i ∈ D.F, ∑ j, (D.a i j * Phi (D.d g i j / D.r i j)) • (D.Z i - D.Z j)

/-- `H`, its second derivative: `∑ a φ(d / r) / r (Z_i - Z_j)(Z_i - Z_j)'` -/
noncomputable def bend (g v : E) : E :=
  ∑ i ∈ D.F, ∑ j, (D.a i j * (phi (D.d g i j / D.r i j) / D.r i j) * ⟪D.Z i - D.Z j, v⟫_ℝ) • (D.Z i - D.Z j)

variable {D}

/-- They are the slope and the second derivative along every line. -/
theorem rank_slopes (g c : E) : HasDerivAt (fun t : ℝ => D.loss (g + t • c)) ⟪slope D g, c⟫_ℝ 0 ∧
    HasDerivAt (deriv fun t : ℝ => D.loss (g + t • c)) ⟪c, bend D g c⟫_ℝ 0 := by
  have h := fun t => Pairs.loss_line (D := D) g c t
  have hd : (deriv fun t : ℝ => D.loss (g + t • c)) = fun t => ∑ i ∈ D.F, ∑ j, D.a i j * (Phi (D.d (g + t • c) i j / D.r i j) *
    (⟪c, D.Z i⟫_ℝ - ⟪c, D.Z j⟫_ℝ)) := funext fun t => (h t).1.deriv
  rw [hd]
  refine ⟨(h 0).1.congr_deriv ?_, (h 0).2.congr_deriv ?_⟩
  · simp only [zero_smul, add_zero, slope, sum_inner, inner_smul_left, conj_trivial]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [inner_sub_left, real_inner_comm c, real_inner_comm c]; ring
  · simp only [zero_smul, add_zero, bend, inner_sum, inner_smul_right]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [inner_sub_left, inner_sub_right, real_inner_comm c, real_inner_comm c]; ring

omit [Fintype ι] in
/-- "By the inequality of Cauchy and Schwarz `|x' k| / r ≤ κ`", `κ² = k' Γ⁻¹ k`. -/
lemma cauchy {k l : E} (hl : D.G l = k) (x : E) : ⟪x, k⟫_ℝ ^ 2 ≤ ⟪x, D.G x⟫_ℝ * ⟪k, l⟫_ℝ := by
  have hpos : ∀ v, 0 ≤ ⟪v, D.G v⟫_ℝ := fun v => by
    by_cases h : v = 0
    · rw [h]; simp
    · exact (D.G_pos v h).le
  have h1 : ∀ t : ℝ, 0 ≤ ⟪k, l⟫_ℝ * (t * t) + (-2 * ⟪x, k⟫_ℝ) * t + ⟪x, D.G x⟫_ℝ := fun t => by
    have h2 := hpos (x - t • l)
    rw [map_sub, map_smul, hl, inner_sub_left, inner_sub_right, inner_sub_right, inner_smul_left, inner_smul_right, inner_smul_left,
      inner_smul_right, D.G_symm l x, hl, real_inner_comm k l] at h2
    simp only [conj_trivial] at h2
    linarith
  have h3 := discrim_le_zero h1
  rw [discrim] at h3; nlinarith

/-- **Theorem 21** of other_measures.rst (the fit in hand): with `U` the slope and `H` the second derivative of the loss at a point `g`,
`k = -H⁻¹ U` and `κ² = k' Γ⁻¹ k`: if `κ ≤ 2.5·10⁻⁵` and no pair has `|d| / r > 1 / (1000 κ)`, the loss is nowhere lower than at `g` by more than
`0.51 U' H⁻¹ U`, which is `-0.51 U' k`. (`l` is `Γ⁻¹ k`.) -/
theorem rank_ceiling {g k l : E} (hk : bend D g k = -slope D g) (hl : D.G l = k) {kap : ℝ} (hk0 : 0 ≤ kap) (hkap : kap ^ 2 = ⟪k, l⟫_ℝ)
    (hsmall : kap ≤ 25 / 1000000) (hfar : ∀ i ∈ D.F, ∀ j, D.Z i ≠ D.Z j → |D.d g i j| / D.r i j * kap ≤ 1 / 1000) (y : E) :
    D.loss g - 51 / 100 * -⟪slope D g, k⟫_ℝ ≤ D.loss y := by
  classical
  -- the tangent of each pair
  have hpair : ∀ i ∈ D.F, ∀ j, ∃ lam : ℝ, (D.Z i ≠ D.Z j → lam = Phi (D.d g i j / D.r i j) +
      phi (D.d g i j / D.r i j) * (⟪D.Z i - D.Z j, k⟫_ℝ / D.r i j)) ∧
      D.term i j g - 51 / 100 * (D.a i j * (phi (D.d g i j / D.r i j) / D.r i j * ⟪D.Z i - D.Z j, k⟫_ℝ ^ 2)) +
        D.a i j * (lam * (D.d y i j - D.d g i j)) ≤ D.term i j y := fun i hi j => by
    by_cases h : D.Z i = D.Z j
    · refine ⟨0, fun h' => absurd h h', ?_⟩
      rw [Pairs.term, Pairs.term, Pairs.d_same h y g, h]; simp
    · have hr := Pairs.r_pos h
      have ha := D.a_pos i j
      set q := D.d g i j / D.r i j with hq
      set s := ⟪D.Z i - D.Z j, k⟫_ℝ / D.r i j with hs
      have hs1 : |s| ≤ kap := by
        refine abs_le_of_sq_le_sq ?_ hk0
        rw [hs, div_pow, div_le_iff₀ (by positivity), Pairs.r, sq_sqrt (D.G_pos _ (sub_ne_zero.mpr h)).le, hkap, mul_comm]
        exact cauchy hl _
      have hq1 : |q| * kap ≤ 1 / 1000 := by rw [hq, abs_div, abs_of_pos hr]; exact hfar i hi j h
      obtain ⟨q', hlam, hgap⟩ := tangent_near hk0 hsmall hq1 hs1
      refine ⟨Phi q', fun _ => hlam, ?_⟩
      rw [Pairs.term_eq h, Pairs.term_eq h]
      have h1 := psi_tangent (D.d y i j / D.r i j) q'
      have h2 : phi q * s ^ 2 / (2 * (1 - 1 / 490)) ≤ 51 / 100 * (phi q * s ^ 2) := by
        rw [div_le_iff₀ (by norm_num)]
        have : 0 ≤ phi q * s ^ 2 := mul_nonneg (normal.phi_pos q).le (sq_nonneg _)
        nlinarith
      have h3 : psi q - 51 / 100 * (phi q * s ^ 2) + Phi q' * (D.d y i j / D.r i j - q) ≤ psi (D.d y i j / D.r i j) := by linarith
      have h4 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h3 hr.le) ha.le
      refine le_trans (le_of_eq ?_) h4
      rw [hs, hq]; field_simp
  choose! lam hlam hle using hpair
  -- the sum of the tangents does not depend on the coefficients
  have hsum : ∑ i ∈ D.F, ∑ j, D.a i j * (lam i j * (D.d y i j - D.d g i j)) = 0 := by
    have h1 : ∀ i j, D.d y i j - D.d g i j = ⟪D.Z i - D.Z j, y - g⟫_ℝ := fun i j => by
      simp only [Pairs.d, inner_sub_left, inner_sub_right, real_inner_comm]; ring
    have h2 : ∑ i ∈ D.F, ∑ j, D.a i j * (lam i j * (D.d y i j - D.d g i j)) = ⟪slope D g + bend D g k, y - g⟫_ℝ := by
      simp only [slope, bend, ← Finset.sum_add_distrib, sum_inner]
      refine Finset.sum_congr rfl fun i hi => Finset.sum_congr rfl fun j _ => ?_
      rw [h1, ← add_smul, inner_smul_left, conj_trivial]
      by_cases h : D.Z i = D.Z j
      · rw [h]; simp
      · rw [hlam i hi j h]; ring
    rw [h2, hk, add_neg_cancel, inner_zero_left]
  have hbend : ∑ i ∈ D.F, ∑ j, D.a i j * (phi (D.d g i j / D.r i j) / D.r i j * ⟪D.Z i - D.Z j, k⟫_ℝ ^ 2) = -⟪slope D g, k⟫_ℝ := by
    rw [← inner_neg_left, ← hk]
    simp only [bend, sum_inner, inner_smul_left, conj_trivial]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  have h5 := Finset.sum_le_sum fun i (hi : i ∈ D.F) => Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => hle i hi j
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum] at h5
  rw [hbend] at h5
  have h6 : ∑ i ∈ D.F, ∑ j, D.a i j * (lam i j * (D.d y i j - D.d g i j)) = 0 := hsum
  simp only [mul_sub, Finset.sum_sub_distrib, Pairs.loss, Pairs.term] at h5 h6 ⊢
  linarith

end Surpyval.OtherMeasuresRankCeiling

#print axioms Surpyval.OtherMeasuresRankCeiling.rank_slopes
#print axioms Surpyval.OtherMeasuresRankCeiling.rank_ceiling
