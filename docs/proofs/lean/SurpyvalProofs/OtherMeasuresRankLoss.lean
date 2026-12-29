import SurpyvalProofs.DirectMomentsRoots
import SurpyvalProofs.CoxSubcohort
import SurpyvalProofs.FirstPageClimb
import SurpyvalProofs.FirstPageCeiling

/-!
# The smoothed Gehan loss of `RankAFT`

`docs/proofs/other_measures.rst`, Theorem 20: when the loss has a lowest point, that it is the only point with a slope of 0, and that a climb
downhill reaches it from any start; and what is said of the log-rank weights.
-/

open Real Set Filter Topology MeasureTheory InnerProductSpace
open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit

namespace Surpyval.OtherMeasuresRankLoss

/-! ## One pair -/

/-- the density and the distribution function of a Normal -/
noncomputable abbrev phi : ℝ → ℝ := normal.phi
noncomputable abbrev Phi : ℝ → ℝ := normal.F

lemma phi_eq (w : ℝ) : phi w = exp (-w ^ 2 / 2) / √(2 * π) := by
  have hp : 0 < √(2 * π) := by positivity
  show exp (-(1 / 2) * w ^ 2 - log (√(2 * π))) = _
  rw [exp_sub, exp_log hp]; congr 2; ring

lemma phi_deriv (w : ℝ) : HasDerivAt phi (-(w * phi w)) w := (normal.hasDerivAt_phi w).congr_deriv (by
  show phi w * -w = _; ring)

/-- `η(d; r) = d Φ(d / r) + r φ(d / r)` -/
noncomputable def eta (d r : ℝ) : ℝ := d * Phi (d / r) + r * phi (d / r)

/-- the same for `r = 1` -/
noncomputable def psi (q : ℝ) : ℝ := q * Phi q + phi q

lemma eta_psi (d : ℝ) {r : ℝ} (hr : 0 < r) : eta d r = r * psi (d / r) := by
  rw [eta, psi]; field_simp

lemma psi_deriv (q : ℝ) : HasDerivAt psi (Phi q) q :=
  (((hasDerivAt_id q).mul (normal.hasDerivAt_F q)).add (phi_deriv q)).congr_deriv (by simp [phi])

lemma psi_cont : Continuous psi := continuous_iff_continuousAt.mpr fun q => (psi_deriv q).continuousAt

/-- "`η` lies above each of its tangents." -/
lemma psi_tangent (q q' : ℝ) : psi q' + Phi q' * (q - q') ≤ psi q := by
  have hd : ∀ x, HasDerivAt (fun x => psi x - Phi q' * x) (Phi x - Phi q') x := fun x =>
    ((psi_deriv x).sub ((hasDerivAt_id x).const_mul (Phi q'))).congr_deriv (by simp)
  have hmono := normal.F_strictMono.monotone
  rcases le_total q' q with h | h
  · have : MonotoneOn (fun x => psi x - Phi q' * x) (Ici q') := monotoneOn_of_deriv_nonneg (convex_Ici _)
      (fun x _ => (hd x).continuousAt.continuousWithinAt) (fun x _ => (hd x).differentiableAt.differentiableWithinAt) fun x hx => by
        rw [(hd x).deriv]; rw [interior_Ici] at hx; exact sub_nonneg.mpr (hmono (le_of_lt hx))
    have := this (mem_Ici.mpr le_rfl) (mem_Ici.mpr h) h
    simp only at this; linarith
  · have : AntitoneOn (fun x => psi x - Phi q' * x) (Iic q') := antitoneOn_of_deriv_nonpos (convex_Iic _)
      (fun x _ => (hd x).continuousAt.continuousWithinAt) (fun x _ => (hd x).differentiableAt.differentiableWithinAt) fun x hx => by
        rw [(hd x).deriv]; rw [interior_Iic] at hx; exact sub_nonpos.mpr (hmono (le_of_lt hx))
    have := this (mem_Iic.mpr h) (mem_Iic.mpr le_rfl) h
    simp only at this; linarith

lemma psi_mono : StrictMono psi := strictMono_of_deriv_pos fun q => by rw [(psi_deriv q).deriv]; exact normal.F_pos q

lemma phi_even (w : ℝ) : phi (-w) = phi w := by rw [phi_eq, phi_eq, neg_sq]

lemma phi_top : Tendsto phi atTop (𝓝 0) := by
  have h : Tendsto (fun w : ℝ => exp (-w) * (exp 1 / √(2 * π))) atTop (𝓝 0) := by
    simpa using (tendsto_exp_neg_atTop_nhds_zero).mul_const (exp 1 / √(2 * π))
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h (fun w => (normal.phi_pos w).le) fun w => ?_
  show phi w ≤ _
  rw [phi_eq, ← mul_div_assoc, ← exp_add]
  gcongr
  nlinarith [sq_nonneg (w - 1)]

/-- "`η(d; r) = E[(d + r N)⁺]`", `N` standard normal. -/
theorem rank_loss_is_mean (d : ℝ) {r : ℝ} (hr : 0 < r) : eta d r = ∫ w, max (d + r * w) 0 * phi w := by
  have hd : ∀ w, HasDerivAt (fun w => -(d * normal.S w + r * phi w)) ((d + r * w) * phi w) w := fun w =>
    (((normal.hasDerivAt_S w).const_mul d).add ((phi_deriv w).const_mul r)).neg.congr_deriv (by simp only [phi]; ring)
  have hS : Tendsto normal.S atTop (𝓝 0) := by
    have h1 : normal.S = fun w => 1 - normal.F w := by funext w; linarith [normal.F_add_S w]
    rw [h1]; simpa using (DirectMomentsRoots.tendsto_F_top).const_sub 1
  have hlim : Tendsto (fun w => -(d * normal.S w + r * phi w)) atTop (𝓝 0) := by
    simpa using ((hS.const_mul d).add (phi_top.const_mul r)).neg
  have h1 := integral_Ioi_of_hasDerivAt_of_nonneg' (a := -d / r) (fun w _ => hd w) (fun w hw => by
    have : -d / r < w := hw
    rw [div_lt_iff₀ hr] at this
    exact mul_nonneg (by linarith) (normal.phi_pos w).le) hlim
  have h2 : ∫ w, max (d + r * w) 0 * phi w = ∫ w in Ioi (-d / r), (d + r * w) * phi w := by
    rw [← integral_indicator measurableSet_Ioi]
    congr 1; funext w
    by_cases h : -d / r < w
    · rw [indicator_of_mem (mem_Ioi.mpr h), max_eq_left]
      rw [div_lt_iff₀ hr] at h; linarith
    · rw [indicator_of_notMem (by simpa using h), max_eq_right, zero_mul]
      rw [not_lt, le_div_iff₀ hr] at h; linarith
  have h3 : normal.S (-d / r) = Phi (d / r) := by
    rw [normal.S_eq, neg_div, neg_neg]
    show ∫ x in Iic (d / r), normal.mirror.phi x = ∫ x in Iic (d / r), normal.phi x
    congr 1; funext x; rw [normal.mirror_phi]; exact phi_even x
  rw [h2, h1, h3, neg_div, phi_even, eta]; ring

lemma psi_nonneg (q : ℝ) : 0 ≤ psi q := by
  have h := rank_loss_is_mean q one_pos
  rw [eta, div_one, one_mul] at h
  rw [psi, h]
  exact integral_nonneg fun w => mul_nonneg (le_max_right _ _) (normal.phi_pos w).le

/-! ## The loss -/

variable {ι : Type*} [Fintype ι] {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The data of a fit by Gehan's weights: the logs `Y` of the ages, the covariates `Z`, which units failed, the weight of each pair, above 0,
and `Γ`, positive definite. -/
structure Pairs (ι E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] where
  /-- the log ages -/
  Y : ι → ℝ
  /-- the covariates -/
  Z : ι → E
  /-- the failures -/
  F : Finset ι
  /-- the weights of the pairs -/
  a : ι → ι → ℝ
  /-- the matrix of the smoothing -/
  G : E →ₗ[ℝ] E
  a_pos : ∀ i j, 0 < a i j
  G_symm : ∀ u v, ⟪u, G v⟫_ℝ = ⟪v, G u⟫_ℝ
  G_pos : ∀ v, v ≠ 0 → 0 < ⟪v, G v⟫_ℝ

variable (D : Pairs ι E)

namespace Pairs

/-- `d_ij = e_j - e_i`, `e` the residuals `Y - γ' Z` -/
noncomputable def d (g : E) (i j : ι) : ℝ := (D.Y j - ⟪g, D.Z j⟫_ℝ) - (D.Y i - ⟪g, D.Z i⟫_ℝ)

/-- `r_ij`, the root of `(Z_i - Z_j)' Γ (Z_i - Z_j)` -/
noncomputable def r (i j : ι) : ℝ := √⟪D.Z i - D.Z j, D.G (D.Z i - D.Z j)⟫_ℝ

/-- the smoothed loss, over each failure `i` and each unit `j` -/
noncomputable def loss (g : E) : ℝ := ∑ i ∈ D.F, ∑ j, D.a i j * eta (D.d g i j) (D.r i j)

/-- the direction of the page: every failure has the lowest value of `c' Z` among all units, and some unit a higher one -/
def Bad (c : E) : Prop := (∀ i ∈ D.F, ∀ j, ⟪c, D.Z i⟫_ℝ ≤ ⟪c, D.Z j⟫_ℝ) ∧ ∃ i ∈ D.F, ∃ j, ⟪c, D.Z i⟫_ℝ < ⟪c, D.Z j⟫_ℝ

/-- no covariate, and no mix of them, is constant -/
def Vary : Prop := ∀ c, c ≠ 0 → ∃ i j, ⟪c, D.Z i⟫_ℝ ≠ ⟪c, D.Z j⟫_ℝ

variable {D}

omit [Fintype ι] in
lemma r_pos {i j : ι} (h : D.Z i ≠ D.Z j) : 0 < D.r i j := sqrt_pos.mpr (D.G_pos _ (sub_ne_zero.mpr h))

omit [Fintype ι] in
lemma d_line (g c : E) (t : ℝ) (i j : ι) : D.d (g + t • c) i j = D.d g i j + t * (⟪c, D.Z i⟫_ℝ - ⟪c, D.Z j⟫_ℝ) := by
  simp only [d, inner_add_left, inner_smul_left, conj_trivial]; ring

omit [Fintype ι] in
/-- "A pair with the same covariates does not depend on `γ`." -/
lemma d_same {i j : ι} (h : D.Z i = D.Z j) (g g' : E) : D.d g i j = D.d g' i j := by simp only [d, h]; ring

/-- one pair -/
noncomputable def term (D : Pairs ι E) (i j : ι) (g : E) : ℝ := D.a i j * eta (D.d g i j) (D.r i j)

omit [Fintype ι] in
lemma term_eq {i j : ι} (h : D.Z i ≠ D.Z j) (g : E) : D.term i j g = D.a i j * (D.r i j * psi (D.d g i j / D.r i j)) := by
  rw [term, eta_psi _ (r_pos h)]

omit [Fintype ι] in
/-- the slopes of one pair along a line -/
lemma term_line (g c : E) (i j : ι) (t : ℝ) :
    HasDerivAt (fun t : ℝ => D.term i j (g + t • c)) (D.a i j * (Phi (D.d (g + t • c) i j / D.r i j) * (⟪c, D.Z i⟫_ℝ - ⟪c, D.Z j⟫_ℝ))) t ∧
    HasDerivAt (fun t : ℝ => D.a i j * (Phi (D.d (g + t • c) i j / D.r i j) * (⟪c, D.Z i⟫_ℝ - ⟪c, D.Z j⟫_ℝ)))
      (D.a i j * (phi (D.d (g + t • c) i j / D.r i j) / D.r i j * (⟪c, D.Z i⟫_ℝ - ⟪c, D.Z j⟫_ℝ) ^ 2)) t := by
  by_cases h : D.Z i = D.Z j
  · have h1 : (fun t : ℝ => D.term i j (g + t • c)) = fun _ => D.term i j g := by
      funext t; rw [term, term, d_same h _ g]
    rw [h1, h]
    simp only [sub_self, mul_zero]
    exact ⟨hasDerivAt_const _ _, by simpa using hasDerivAt_const t (0 : ℝ)⟩
  · have hr := r_pos h
    have h0 : HasDerivAt (fun t : ℝ => D.d (g + t • c) i j / D.r i j) ((⟪c, D.Z i⟫_ℝ - ⟪c, D.Z j⟫_ℝ) / D.r i j) t := by
      simp only [d_line]
      exact ((((hasDerivAt_id t).mul_const _).const_add _).div_const _).congr_deriv (by simp)
    constructor
    · simp only [term_eq h]
      have h1 : HasDerivAt (fun t : ℝ => psi (D.d (g + t • c) i j / D.r i j)) _ t := (psi_deriv _).comp t h0
      refine ((h1.const_mul (D.r i j)).const_mul (D.a i j)).congr_deriv ?_
      field_simp
    · have h1 : HasDerivAt (fun t : ℝ => Phi (D.d (g + t • c) i j / D.r i j)) _ t := (normal.hasDerivAt_F _).comp t h0
      refine ((h1.mul_const (⟪c, D.Z i⟫_ℝ - ⟪c, D.Z j⟫_ℝ)).const_mul (D.a i j)).congr_deriv ?_
      simp only [phi]; ring

lemma loss_line (g c : E) (t : ℝ) :
    HasDerivAt (fun t : ℝ => D.loss (g + t • c)) (∑ i ∈ D.F, ∑ j, D.a i j * (Phi (D.d (g + t • c) i j / D.r i j) *
      (⟪c, D.Z i⟫_ℝ - ⟪c, D.Z j⟫_ℝ))) t ∧
    HasDerivAt (fun t : ℝ => ∑ i ∈ D.F, ∑ j, D.a i j * (Phi (D.d (g + t • c) i j / D.r i j) * (⟪c, D.Z i⟫_ℝ - ⟪c, D.Z j⟫_ℝ)))
      (∑ i ∈ D.F, ∑ j, D.a i j * (phi (D.d (g + t • c) i j / D.r i j) / D.r i j * (⟪c, D.Z i⟫_ℝ - ⟪c, D.Z j⟫_ℝ) ^ 2)) t :=
  ⟨HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => (term_line g c i j t).1,
    HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => (term_line g c i j t).2⟩

/-- "It is positive definite": the second derivative along `c ≠ 0` is above 0. -/
lemma bend_pos (hF : D.F.Nonempty) (hv : D.Vary) (g : E) {c : E} (hc : c ≠ 0) :
    0 < ∑ i ∈ D.F, ∑ j, D.a i j * (phi (D.d g i j / D.r i j) / D.r i j * (⟪c, D.Z i⟫_ℝ - ⟪c, D.Z j⟫_ℝ) ^ 2) := by
  have h0 : ∀ i j, 0 ≤ D.a i j * (phi (D.d g i j / D.r i j) / D.r i j * (⟪c, D.Z i⟫_ℝ - ⟪c, D.Z j⟫_ℝ) ^ 2) := fun i j =>
    mul_nonneg (D.a_pos i j).le (mul_nonneg (div_nonneg (normal.phi_pos _).le (sqrt_nonneg _)) (sq_nonneg _))
  obtain ⟨i, hi⟩ := hF
  -- some unit has another value than the failure `i`
  obtain ⟨j, hj⟩ : ∃ j, ⟪c, D.Z i⟫_ℝ ≠ ⟪c, D.Z j⟫_ℝ := by
    by_contra hno
    push Not at hno
    obtain ⟨a, b, hab⟩ := hv c hc
    exact hab ((hno a).symm.trans (hno b))
  have hZ : D.Z i ≠ D.Z j := fun h => hj (by rw [h])
  refine Finset.sum_pos' (fun i _ => Finset.sum_nonneg fun j _ => h0 i j) ⟨i, hi, ?_⟩
  refine Finset.sum_pos' (fun j _ => h0 i j) ⟨j, Finset.mem_univ j, ?_⟩
  have : 0 < (⟪c, D.Z i⟫_ℝ - ⟪c, D.Z j⟫_ℝ) ^ 2 := by have := sub_ne_zero.mpr hj; positivity
  exact mul_pos (D.a_pos i j) (mul_pos (div_pos (normal.phi_pos _) (r_pos hZ)) this)

lemma loss_strict (hF : D.F.Nonempty) (hv : D.Vary) (g : E) {c : E} (hc : c ≠ 0) :
    StrictConcaveOn ℝ univ fun t : ℝ => -D.loss (g + t • c) :=
  CoxSubcohort.strict_of_line (F := fun g => -D.loss g) fun t =>
    ⟨(loss_line g c t).1.neg, (loss_line g c t).2.neg, neg_neg_of_pos (bend_pos hF hv _ hc)⟩

lemma loss_concave : ConcaveOn ℝ univ fun g => -D.loss g := CoxSubcohort.concave_of_lines fun g c =>
  ⟨_, _, fun t => ⟨(loss_line g c t).1.neg, (loss_line g c t).2.neg, neg_nonpos_of_nonneg (Finset.sum_nonneg fun i _ =>
    Finset.sum_nonneg fun j _ => mul_nonneg (D.a_pos i j).le (mul_nonneg (div_nonneg (normal.phi_pos _).le (sqrt_nonneg _)) (sq_nonneg _)))⟩⟩

/-! ### It is smooth -/

lemma Phi_smooth : ContDiff ℝ 1 Phi := by
  have h : deriv Phi = phi := funext fun w => (normal.hasDerivAt_F w).deriv
  refine contDiff_one_iff_deriv.mpr ⟨fun w => (normal.hasDerivAt_F w).differentiableAt, ?_⟩
  rw [h]; exact normal.cont_phi

lemma psi_smooth : ContDiff ℝ 2 psi := by
  have h : deriv psi = Phi := funext fun w => (psi_deriv w).deriv
  rw [show (2 : WithTop ℕ∞) = 1 + 1 by norm_num, contDiff_succ_iff_deriv]
  exact ⟨fun w => (psi_deriv w).differentiableAt, by simp, by rw [h]; exact Phi_smooth⟩

lemma loss_smooth : ContDiff ℝ 2 D.loss := by
  refine ContDiff.sum fun i _ => ContDiff.sum fun j _ => ?_
  by_cases h : D.Z i = D.Z j
  · have : (fun g => D.a i j * eta (D.d g i j) (D.r i j)) = fun _ => D.a i j * eta (D.d 0 i j) (D.r i j) := by
      funext g; rw [d_same h g 0]
    rw [this]; exact contDiff_const
  · have : (fun g => D.a i j * eta (D.d g i j) (D.r i j)) = fun g => D.a i j * (D.r i j * psi (D.d g i j / D.r i j)) :=
      funext fun g => term_eq h g
    rw [this]
    refine contDiff_const.mul (contDiff_const.mul (psi_smooth.comp ?_))
    have hin : ∀ z : E, ContDiff ℝ 2 fun g : E => ⟪g, z⟫_ℝ := fun z => contDiff_id.inner ℝ contDiff_const
    exact ((contDiff_const.sub (hin _)).sub (contDiff_const.sub (hin _))).div_const _

/-! ### Theorem 20 -/

/-- along the page's direction the loss falls, from every point -/
lemma falls_along_bad {c : E} (hc : D.Bad c) (g : E) : StrictAnti fun t : ℝ => D.loss (g + t • c) := by
  intro s t hst
  obtain ⟨h1, i0, hi0, j0, hlt⟩ := hc
  have hle : ∀ i ∈ D.F, ∀ j, D.term i j (g + t • c) ≤ D.term i j (g + s • c) := fun i hi j => by
    by_cases h : D.Z i = D.Z j
    · rw [term, term, d_same h]
    · rw [term_eq h, term_eq h]
      have := (D.a_pos i j).le; have hr := r_pos h
      refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (psi_mono.monotone ?_) hr.le) this
      rw [d_line, d_line]
      have h2 := mul_nonneg (sub_nonneg.mpr hst.le) (sub_nonneg.mpr (h1 i hi j))
      exact div_le_div_of_nonneg_right (by linarith) hr.le
  have hZ : D.Z i0 ≠ D.Z j0 := fun h => by rw [h] at hlt; exact lt_irrefl _ hlt
  refine Finset.sum_lt_sum (fun i hi => Finset.sum_le_sum fun j _ => hle i hi j) ⟨i0, hi0, Finset.sum_lt_sum
    (fun j _ => hle i0 hi0 j) ⟨j0, Finset.mem_univ _, ?_⟩⟩
  show D.term i0 j0 _ < D.term i0 j0 _
  rw [term_eq hZ, term_eq hZ]
  refine mul_lt_mul_of_pos_left (mul_lt_mul_of_pos_left (psi_mono ?_) (r_pos hZ)) (D.a_pos i0 j0)
  rw [d_line, d_line]
  exact div_lt_div_of_pos_right (by nlinarith) (r_pos hZ)

/-- without such a direction the loss goes to infinity along every line -/
lemma rises_along (hF : D.F.Nonempty) (hv : D.Vary) (hno : ¬∃ c, D.Bad c) (g : E) {c : E} (hc : c ≠ 0) :
    Tendsto (fun t : ℝ => D.loss (g + t • c)) atTop atTop := by
  -- some pair has a slope above 0
  obtain ⟨i0, hi0, j0, hlt⟩ : ∃ i ∈ D.F, ∃ j, ⟪c, D.Z j⟫_ℝ < ⟪c, D.Z i⟫_ℝ := by
    by_contra hcon
    push Not at hcon
    obtain ⟨i, hi⟩ := hF
    refine hno ⟨c, hcon, i, hi, ?_⟩
    by_contra hcon2
    push Not at hcon2
    obtain ⟨a, b, hab⟩ := hv c hc
    exact hab ((le_antisymm (hcon2 a) (hcon i hi a)).trans (le_antisymm (hcon2 b) (hcon i hi b)).symm)
  have hZ : D.Z i0 ≠ D.Z j0 := fun h => by rw [h] at hlt; exact lt_irrefl _ hlt
  have hr := r_pos hZ
  have ha := D.a_pos i0 j0
  -- the others are bounded below
  have hlow : ∀ i j, ∃ m, ∀ g, m ≤ D.term i j g := fun i j => by
    by_cases h : D.Z i = D.Z j
    · exact ⟨D.term i j 0, fun g => by rw [term, term, d_same h g 0]⟩
    · exact ⟨0, fun g => by rw [term_eq h]; exact mul_nonneg (D.a_pos i j).le (mul_nonneg (r_pos h).le (psi_nonneg _))⟩
  choose m hm using hlow
  set s := ⟪c, D.Z i0⟫_ℝ - ⟪c, D.Z j0⟫_ℝ with hs
  have hs0 : 0 < s := sub_pos.mpr hlt
  have h1 : ∀ t : ℝ, D.a i0 j0 * (D.r i0 j0 * (psi 0 + Phi 0 * (D.d g i0 j0 / D.r i0 j0))) + t * (D.a i0 j0 * (Phi 0 * s)) ≤
      D.term i0 j0 (g + t • c) := fun t => by
    rw [term_eq hZ]
    have h2 := psi_tangent (D.d (g + t • c) i0 j0 / D.r i0 j0) 0
    rw [sub_zero] at h2
    calc _ = D.a i0 j0 * (D.r i0 j0 * (psi 0 + Phi 0 * (D.d (g + t • c) i0 j0 / D.r i0 j0))) := by rw [d_line]; field_simp; ring
      _ ≤ _ := by gcongr
  have hpos : 0 < D.a i0 j0 * (Phi 0 * s) := mul_pos ha (mul_pos (normal.F_pos 0) hs0)
  classical
  set M := ∑ i ∈ D.F, ∑ j, m i j with hM
  refine tendsto_atTop_mono (f := fun t : ℝ => (M - m i0 j0 + D.a i0 j0 * (D.r i0 j0 * (psi 0 + Phi 0 * (D.d g i0 j0 / D.r i0 j0)))) +
    t * (D.a i0 j0 * (Phi 0 * s))) (fun t => ?_) (tendsto_atTop_add_const_left _ _ (tendsto_id.atTop_mul_const hpos))
  have h3 : M + (D.term i0 j0 (g + t • c) - m i0 j0) ≤ D.loss (g + t • c) := by
    have h4 : ∑ i ∈ D.F, ∑ j, (D.term i j (g + t • c) - m i j) = D.loss (g + t • c) - M := by
      simp only [Finset.sum_sub_distrib]; rfl
    have h5 : D.term i0 j0 (g + t • c) - m i0 j0 ≤ ∑ i ∈ D.F, ∑ j, (D.term i j (g + t • c) - m i j) := by
      refine (Finset.single_le_sum (f := fun j => D.term i0 j (g + t • c) - m i0 j) (fun j _ => sub_nonneg.mpr (hm i0 j _))
        (Finset.mem_univ j0)).trans ?_
      exact Finset.single_le_sum (f := fun i => ∑ j, (D.term i j (g + t • c) - m i j))
        (fun i _ => Finset.sum_nonneg fun j _ => sub_nonneg.mpr (hm i j _)) hi0
    linarith
  have := h1 t
  linarith

variable [FiniteDimensional ℝ E]

/-- a lowest point, if there is no such direction -/
lemma lowest_exists (hF : D.F.Nonempty) (hv : D.Vary) (hno : ¬∃ c, D.Bad c) : ∃ g, ∀ y, D.loss g ≤ D.loss y := by
  obtain ⟨g, hg⟩ := CoxHill.cox_has_best (F := fun g => -D.loss g) loss_concave loss_smooth.continuous.neg ⊥
    (fun c hc x => by rw [(Submodule.mem_bot ℝ).mp hc, add_zero]) fun c hc => by
      have := rises_along hF hv hno 0 fun h => hc ((Submodule.mem_bot ℝ).mpr h)
      exact tendsto_neg_atTop_atBot.comp this
  exact ⟨g, fun y => neg_le_neg_iff.mp (hg y)⟩

/-- **Theorem 20** of other_measures.rst. With a failure, and no covariate nor mix of them constant: the loss has a lowest point exactly if there
is no direction in which every failure has the lowest value among all units and some unit a higher one. There is then exactly one, and a point
has a slope of zero exactly if it is that one. With such a direction the loss falls along it from every point. -/
theorem rank_lowest (hF : D.F.Nonempty) (hv : D.Vary) :
    ((∃ g, ∀ y, D.loss g ≤ D.loss y) ↔ ¬∃ c, D.Bad c) ∧
    ((¬∃ c, D.Bad c) → (∃! g, ∀ y, D.loss g ≤ D.loss y) ∧ ∀ g, gradient D.loss g = 0 ↔ ∀ y, D.loss g ≤ D.loss y) ∧
    ∀ c, D.Bad c → ∀ g, StrictAnti fun t : ℝ => D.loss (g + t • c) := by
  have hzero : ∀ g, gradient D.loss g = 0 ↔ ∀ y, D.loss g ≤ D.loss y := fun g => by
    have hd : DifferentiableAt ℝ D.loss g := (loss_smooth.differentiable two_ne_zero) g
    constructor
    · intro h y
      have h1 : HasGradientAt (fun g => -D.loss g) 0 g := by
        have h2 := hd.hasGradientAt
        rw [h] at h2
        have h3 := h2.hasFDerivAt.fun_neg
        rw [hasGradientAt_iff_hasFDerivAt]
        simpa using h3
      have := FirstPageCeiling.below_plane loss_concave (mem_univ g) (mem_univ y) h1
      rw [inner_zero_left, add_zero] at this
      exact neg_le_neg_iff.mp this
    · intro h
      have h1 : IsLocalMin D.loss g := Eventually.of_forall h
      rw [gradient, h1.fderiv_eq_zero, map_zero]
  refine ⟨⟨?_, lowest_exists hF hv⟩, fun hno => ⟨?_, hzero⟩, fun c hc g => falls_along_bad hc g⟩
  · rintro ⟨g, hg⟩ ⟨c, hc⟩
    have := falls_along_bad hc g (zero_lt_one' ℝ)
    simp only [zero_smul, add_zero] at this
    exact absurd (hg _) (not_le.mpr this)
  · obtain ⟨g, hg⟩ := lowest_exists hF hv hno
    refine ⟨g, hg, fun y hy => ?_⟩
    by_contra hne
    have h1 := (loss_strict hF hv g (sub_ne_zero.mpr hne)).2 (mem_univ 0) (mem_univ 1) zero_ne_one (by norm_num : (0 : ℝ) < 1 / 2)
      (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
    simp only [zero_smul, add_zero, one_smul, add_sub_cancel, smul_eq_mul] at h1
    have h2 := hg (g + (1 / 2 * 0 + 1 / 2 * 1 : ℝ) • (y - g))
    have h3 := le_antisymm (hy g) (hg y)
    linarith

/-- the points at which the loss is at most some number are a closed and bounded set -/
lemma level_compact (hF : D.F.Nonempty) (hv : D.Vary) (hno : ¬∃ c, D.Bad c) (m : ℝ) : IsCompact {g | D.loss g ≤ m} := by
  obtain ⟨⟨g0, hg0, hu⟩, -⟩ := (rank_lowest hF hv).2.1 hno
  have hcont : Continuous D.loss := loss_smooth.continuous
  refine Metric.isCompact_of_isClosed_isBounded (isClosed_le hcont continuous_const) ?_
  rcases subsingleton_or_nontrivial E with hE | hE
  · exact Set.subsingleton_of_subsingleton.finite.isBounded
  -- on the sphere of radius 1 about the lowest point the loss is higher by some number
  obtain ⟨v, hv1, hmin⟩ := (isCompact_sphere (0 : E) 1).exists_isMinOn (NormedSpace.sphere_nonempty.mpr zero_le_one)
    ((hcont.comp (continuous_const.add continuous_id)).continuousOn (f := fun v => D.loss (g0 + v)))
  set del := D.loss (g0 + v) - D.loss g0 with hdel
  have hdel0 : 0 < del := by
    rw [hdel, sub_pos]
    refine lt_of_le_of_ne (hg0 _) fun h => ?_
    have h1 := hu (g0 + v) fun y => by rw [← h]; exact hg0 y
    have h2 : v = 0 := by simpa using h1
    rw [h2] at hv1; simp at hv1
  refine (Metric.isBounded_closedBall (x := g0) (r := max 1 ((m - D.loss g0) / del))).subset fun y hy => ?_
  rw [Metric.mem_closedBall, dist_eq_norm]
  by_contra hfar
  rw [not_le, max_lt_iff] at hfar
  obtain ⟨h1, h2⟩ := hfar
  set R := ‖y - g0‖ with hR
  have hR0 : 0 < R := by linarith
  -- by convexity it is `R` times higher at `y`
  have hu1 : R⁻¹ • (y - g0) ∈ Metric.sphere (0 : E) 1 := by
    rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, hR, norm_norm, inv_mul_cancel₀ hR0.ne']
  have h3 : D.loss (g0 + v) ≤ D.loss (g0 + R⁻¹ • (y - g0)) := hmin hu1
  have h4 := loss_concave (D := D) |>.2 (mem_univ g0) (mem_univ y) (sub_nonneg.mpr (inv_le_one_of_one_le₀ h1.le)) (inv_nonneg.mpr hR0.le) (by ring)
  have h5 : (1 - R⁻¹) • g0 + R⁻¹ • y = g0 + R⁻¹ • (y - g0) := by rw [sub_smul, one_smul, smul_sub]; abel
  rw [h5] at h4
  simp only [smul_eq_mul] at h4
  have h6 : D.loss y ≤ m := hy
  rw [div_lt_iff₀ hdel0] at h2
  have h7 : R * del ≤ D.loss y - D.loss g0 := by
    have h8 : del ≤ R⁻¹ * (D.loss y - D.loss g0) := by rw [hdel]; linarith
    calc R * del ≤ R * (R⁻¹ * (D.loss y - D.loss g0)) := by gcongr
      _ = _ := by rw [← mul_assoc, mul_inv_cancel₀ hR0.ne', one_mul]
  linarith

/-- After Theorem 20 of other_measures.rst: by the proof of Theorem 4 of "Proofs That a Fit Has a Solution" a climb, here downhill, reaches the
lowest point from any start: Newton's steps, or any others `P` with eigenvalues between two numbers above 0, each halved until it gains enough. -/
theorem rank_climb (hF : D.F.Nonempty) (hv : D.Vary) (hno : ¬∃ c, D.Bad c) {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → E →ₗ[ℝ] E} {x : ℕ → E}
    (hx : FirstPageClimb.IsClimb univ (fun g => -D.loss g) lo hi P x) : ∃ g, (∀ y, D.loss g ≤ D.loss y) ∧ Tendsto x atTop (𝓝 g) := by
  obtain ⟨⟨g, hg, hu⟩, hz⟩ := (rank_lowest hF hv).2.1 hno
  refine ⟨g, hg, FirstPageClimb.climb_converges isOpen_univ loss_smooth.neg.contDiffOn hlo hx (mem_univ _) ?_ fun y _ hy => ?_⟩
  · have := level_compact hF hv hno (D.loss (x 0))
    convert this using 1
    ext y; simp
  · refine hu y ((hz y).mp ?_)
    have h1 : fderiv ℝ (fun g => -D.loss g) y = -fderiv ℝ D.loss y := fderiv_fun_neg
    rw [h1, neg_eq_zero] at hy
    rw [gradient, hy, map_zero]

/-- *Log-rank weights*: "The same direction `c` as in Theorem 20 leaves the smoothed equations without a root", whatever weights above 0 the
pairs have. -/
theorem rank_no_root {c : E} (hc : D.Bad c) {b : ι → ι → ℝ} (hb : ∀ i j, 0 < b i j) :
    ∑ i ∈ D.F, ∑ j, b i j • (D.Z i - D.Z j) ≠ 0 := by
  intro h
  obtain ⟨h1, i0, hi0, j0, hlt⟩ := hc
  have h2 : ∑ i ∈ D.F, ∑ j, b i j * (⟪c, D.Z i⟫_ℝ - ⟪c, D.Z j⟫_ℝ) = 0 := by
    have := congrArg (fun v => ⟪c, v⟫_ℝ) h
    simpa only [inner_sum, inner_smul_right, inner_sub_right, inner_zero_right] using this
  have h3 : ∀ i ∈ D.F, ∀ j, b i j * (⟪c, D.Z i⟫_ℝ - ⟪c, D.Z j⟫_ℝ) ≤ 0 := fun i hi j =>
    mul_nonpos_of_nonneg_of_nonpos (hb i j).le (sub_nonpos.mpr (h1 i hi j))
  have h4 : ∑ i ∈ D.F, ∑ j, b i j * (⟪c, D.Z i⟫_ℝ - ⟪c, D.Z j⟫_ℝ) < 0 :=
    Finset.sum_neg' (fun i hi => Finset.sum_nonpos fun j _ => h3 i hi j) ⟨i0, hi0, Finset.sum_neg' (fun j _ => h3 i0 hi0 j)
      ⟨j0, Finset.mem_univ _, mul_neg_of_pos_of_neg (hb i0 j0) (sub_neg.mpr hlt)⟩⟩
  exact h4.ne h2

end Pairs

end Surpyval.OtherMeasuresRankLoss

#print axioms Surpyval.OtherMeasuresRankLoss.rank_loss_is_mean
#print axioms Surpyval.OtherMeasuresRankLoss.Pairs.rank_lowest
#print axioms Surpyval.OtherMeasuresRankLoss.Pairs.rank_climb
#print axioms Surpyval.OtherMeasuresRankLoss.Pairs.rank_no_root
