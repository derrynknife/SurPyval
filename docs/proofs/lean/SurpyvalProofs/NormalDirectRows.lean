import SurpyvalProofs.NormalDirectRange
import SurpyvalProofs.NormalDirectSteps
import SurpyvalProofs.LogisticVerified

/-!
# The Normal and the LogNormal without a search: the likelihood of the rows

Theorem 1 of `docs/proofs/normal_direct.rst`, and what its other theorems need.

A row (`SeenRow` of `LogisticSolved.lean`) has what is known of `n` units: failed at a known age, still running, failed by an age or between two. No unit has a truncation. The page has no covariates, `p = 0`; here a row may have some, `z`, and the mean is then
`m + κ'z`. In `θ = (b, a, γ) = (1/σ, -m/σ, -κ/σ)` a unit failed by the age `y` with the chance `Φ(η)`, `η = b y + a + γ'z` (`odds`). (The page has `a = μ/σ`, with the other sign.)
-/

open Real Set Filter Topology Matrix

namespace Surpyval.NormalDirectRows

open LS NormalDirectLaw NormalDirectRange NormalDirectSteps
open LS (SeenRow seenChance odds oddsVec oddsVec_dot toLine RowsDetermine)

variable {p : ℕ}

/-! ## The likelihood -/

variable {ι : Type*} [Fintype ι]

/-- The log-likelihood of the Normal with the spread `s`; the mean of a unit is `k.1 + k.2 ⬝ᵥ z`. -/
noncomputable def normLik (D : ι → SeenRow p) (s : ℝ) (k : ℝ × (Fin p → ℝ)) : ℝ :=
  ∑ i, (D i).n * log (seenChance (fun x => normalChance (k.1 + k.2 ⬝ᵥ (D i).z) s ⊥ x) (normalDens (k.1 + k.2 ⬝ᵥ (D i).z) s) (D i).seen)

/-- In the numbers of the line. -/
noncomputable def lineNormLik (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : ℝ := normLik D (1 / θ 0) (-θ 1 / θ 0, fun i => -θ i.succ.succ / θ 0)

/-- What a row adds to `F` of the page, for one unit. -/
noncomputable def rowVal (row : SeenRow p) (θ : Fin (p + 2) → ℝ) : ℝ :=
  match row.seen with
  | .failedAt x => odds θ x row.z ^ 2 / 2 - log (θ 0)
  | .running x => psi (-odds θ x row.z)
  | .failedBy x => psi (odds θ x row.z)
  | .failedBetween x y => gapVal (odds θ x row.z) (odds θ y row.z)

/-- Its slope. -/
noncomputable def rowGrad (row : SeenRow p) (θ : Fin (p + 2) → ℝ) : Fin (p + 2) → ℝ :=
  match row.seen with
  | .failedAt x => odds θ x row.z • oddsVec x row.z - (θ 0)⁻¹ • Pi.single 0 1
  | .running x => ratio (-odds θ x row.z) • oddsVec x row.z
  | .failedBy x => -ratio (odds θ x row.z) • oddsVec x row.z
  | .failedBetween x y => p1 (odds θ x row.z) (odds θ y row.z) • oddsVec x row.z - p2 (odds θ x row.z) (odds θ y row.z) • oddsVec y row.z

/-- The matrix of its second slopes. -/
noncomputable def rowHess (row : SeenRow p) (θ : Fin (p + 2) → ℝ) : Matrix (Fin (p + 2)) (Fin (p + 2)) ℝ :=
  match row.seen with
  | .failedAt x => vecMulVec (oddsVec x row.z) (oddsVec x row.z) + ((θ 0)⁻¹ ^ 2) • vecMulVec (Pi.single 0 1) (Pi.single 0 1)
  | .running x => psiBend (-odds θ x row.z) • vecMulVec (oddsVec x row.z) (oddsVec x row.z)
  | .failedBy x => psiBend (odds θ x row.z) • vecMulVec (oddsVec x row.z) (oddsVec x row.z)
  | .failedBetween x y =>
    let u := odds θ x row.z; let v := odds θ y row.z
    (p1 u v * e1 u v) • vecMulVec (oddsVec x row.z) (oddsVec x row.z) + (p2 u v * e2 u v) • vecMulVec (oddsVec y row.z) (oddsVec y row.z) +
      (p1 u v * p2 u v) • vecMulVec (oddsVec y row.z - oddsVec x row.z) (oddsVec y row.z - oddsVec x row.z)

/-- `h'` times that times `h`. -/
noncomputable def rowBend (row : SeenRow p) (θ h : Fin (p + 2) → ℝ) : ℝ :=
  match row.seen with
  | .failedAt x => odds h x row.z ^ 2 + (θ 0)⁻¹ ^ 2 * h 0 ^ 2
  | .running x => psiBend (-odds θ x row.z) * odds h x row.z ^ 2
  | .failedBy x => psiBend (odds θ x row.z) * odds h x row.z ^ 2
  | .failedBetween x y => gapBend (odds θ x row.z) (odds θ y row.z) (odds h x row.z) (odds h y row.z)

/-- `F` of the page, with its slope and second slopes. `b` is the first number of `θ`. -/
noncomputable def fallOf (D : ι → SeenRow p) : Fall (Fin (p + 2)) where
  G θ := ∑ i, (D i).n * rowVal (D i) θ
  g θ := ∑ i, (D i).n • rowGrad (D i) θ
  H θ := ∑ i, (D i).n • rowHess (D i) θ
  v := Pi.single 0 1

lemma dom_iff (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : θ ∈ (fallOf D).Dom ↔ 0 < θ 0 := by simp [Fall.Dom, fallOf]

/-- What does not hang on `θ`. -/
noncomputable def rowConst (row : SeenRow p) : ℝ := match row.seen with | .failedAt _ => log allArea | _ => 0

lemma odds_sub (θ : Fin (p + 2) → ℝ) (x y : ℝ) (z : Fin p → ℝ) : odds θ y z - odds θ x z = θ 0 * (y - x) := by simp only [odds]; ring

lemma odds_lt {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) {x y : ℝ} (h : x < y) (z : Fin p → ℝ) : odds θ x z < odds θ y z := by
  have := mul_pos hb (sub_pos.2 h); rw [← odds_sub θ x y z] at this; linarith

lemma row_log {row : SeenRow p} {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) :
    log (seenChance (fun x => normalChance (-θ 1 / θ 0 + (fun i : Fin p => -θ i.succ.succ / θ 0) ⬝ᵥ row.z) (1 / θ 0) ⊥ x) (normalDens (-θ 1 / θ 0 + (fun i : Fin p => -θ i.succ.succ / θ 0) ⬝ᵥ row.z) (1 / θ 0)) row.seen) =
      -rowVal row θ - rowConst row := by
  obtain ⟨seen, n, z⟩ := row
  have hb' := hb.ne'
  have hA := allArea_pos
  set m := -θ 1 / θ 0 + (fun i : Fin p => -θ i.succ.succ / θ 0) ⬝ᵥ z with hm
  have ez : ∀ x : ℝ, (x - m) / (1 / θ 0) = odds θ x z := fun x => by
    have : (fun i : Fin p => -θ i.succ.succ / θ 0) ⬝ᵥ z = -((fun i : Fin p => θ i.succ.succ) ⬝ᵥ z) / θ 0 := by
      simp only [dotProduct]; rw [neg_div, Finset.sum_div, ← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [hm, this, odds]; field_simp; ring
  have eF : ∀ x : ℝ, normalChance m (1 / θ 0) ⊥ x = area (odds θ x z) / allArea := fun x => by rw [normalChance, std_coe, ez]; simp
  cases seen with
  | failedAt x =>
    simp only [seenChance, rowVal, rowConst]
    rw [normalDens, ez, log_div (bell_pos _).ne' (by positivity), log_mul (by positivity) hA.ne', one_div, log_inv, bell, log_exp]; ring
  | running x =>
    simp only [seenChance, rowVal, rowConst, eF, psi]
    rw [area_neg, sub_div, div_self hA.ne']; ring
  | failedBy x => simp only [seenChance, rowVal, rowConst, eF, psi]; ring
  | failedBetween x y => simp only [seenChance, rowVal, rowConst, eF, gapVal, mass]; rw [sub_div]; ring

variable {D : ι → SeenRow p}

/-- The log-likelihood is a number less `F`. -/
theorem lineNormLik_eq {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) : lineNormLik D θ = -(∑ i, (D i).n * rowConst (D i)) - (fallOf D).G θ := by
  simp only [fallOf, lineNormLik, normLik]
  rw [← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by rw [row_log hb]; ring

lemma lineNormLik_toLine (D : ι → SeenRow p) {s : ℝ} (hs : 0 < s) (k : ℝ × (Fin p → ℝ)) : lineNormLik D (toLine s k) = normLik D s k := by
  have h := hs.ne'
  have e1 : 1 / toLine s k 0 = s := by simp [toLine]
  have e2 : -toLine s k 1 / toLine s k 0 = k.1 := by simp [toLine]; field_simp
  have e3 : (fun i : Fin p => -toLine s k i.succ.succ / toLine s k 0) = k.2 := by funext i; simp [toLine]; field_simp
  rw [lineNormLik, e1, e2, e3]

/-! ## `F` is smooth -/

lemma outer (r k h : Fin (p + 2) → ℝ) : k ⬝ᵥ (vecMulVec r r *ᵥ h) = (r ⬝ᵥ h) * (r ⬝ᵥ k) := by
  rw [vecMulVec_mulVec, dotProduct_smul, dotProduct_comm k r]; simp [mul_comm]

lemma hasDeriv_odds (θ h : Fin (p + 2) → ℝ) (x : ℝ) (z : Fin p → ℝ) (t : ℝ) : HasDerivAt (fun t : ℝ => odds (θ + t • h) x z) (odds h x z) t := by
  simp only [← oddsVec_dot, NormalDirectSteps.dot_line]
  simpa using ((hasDerivAt_id t).mul_const (oddsVec x z ⬝ᵥ h)).const_add (oddsVec x z ⬝ᵥ θ)

lemma hasDeriv_b (θ h : Fin (p + 2) → ℝ) (t : ℝ) : HasDerivAt (fun t : ℝ => (θ + t • h) 0) (h 0) t := by
  simpa using ((hasDerivAt_id t).mul_const (h 0)).const_add (θ 0)

lemma at_zero (θ h : Fin (p + 2) → ℝ) : θ + (0 : ℝ) • h = θ := by rw [zero_smul, add_zero]

lemma row_d1 {row : SeenRow p} (hr : row.Legal) {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) (h : Fin (p + 2) → ℝ) :
    HasDerivAt (fun t : ℝ => rowVal row (θ + t • h)) (rowGrad row θ ⬝ᵥ h) 0 := by
  obtain ⟨seen, n, z⟩ := row
  obtain ⟨-, hr⟩ := hr
  have o := fun x => hasDeriv_odds θ h x z 0
  have z0 := at_zero θ h
  cases seen with
  | failedAt x =>
    simp only [rowVal, rowGrad, sub_dotProduct, smul_dotProduct, oddsVec_dot, single_dotProduct, smul_eq_mul, one_mul]
    have b := (hasDeriv_b θ h 0).log (by rw [z0]; exact hb.ne')
    refine ((((o x).pow 2).div_const 2).sub b).congr_deriv ?_
    rw [z0]; push_cast; ring
  | running x =>
    simp only [rowVal, rowGrad, smul_dotProduct, oddsVec_dot, smul_eq_mul]
    refine (HasDerivAt.comp (0 : ℝ) (h₂ := psi) (hasDeriv_psi _) (o x).neg).congr_deriv ?_
    simp only [Pi.neg_apply, z0]; ring
  | failedBy x =>
    simp only [rowVal, rowGrad, smul_dotProduct, oddsVec_dot, smul_eq_mul]
    refine (HasDerivAt.comp (0 : ℝ) (h₂ := psi) (hasDeriv_psi _) (o x)).congr_deriv ?_
    simp only [z0]
  | failedBetween x y =>
    simp only [rowVal, rowGrad, sub_dotProduct, smul_dotProduct, oddsVec_dot, smul_eq_mul]
    refine (normal_between_slopes (by simp only [z0]; exact odds_lt hb hr z) (o x) (o y)).1.congr_deriv ?_
    simp only [z0]

lemma row_d2 {row : SeenRow p} (hr : row.Legal) {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) (h k : Fin (p + 2) → ℝ) :
    HasDerivAt (fun t : ℝ => rowGrad row (θ + t • h) ⬝ᵥ k) (k ⬝ᵥ (rowHess row θ *ᵥ h)) 0 := by
  obtain ⟨seen, n, z⟩ := row
  obtain ⟨-, hr⟩ := hr
  have o := fun x => hasDeriv_odds θ h x z 0
  have z0 := at_zero θ h
  cases seen with
  | failedAt x =>
    simp only [rowHess, rowGrad, sub_dotProduct, smul_dotProduct, oddsVec_dot, single_dotProduct, smul_eq_mul, one_mul, add_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, outer]
    have b := (hasDeriv_b θ h 0).inv (by rw [z0]; exact hb.ne')
    refine (((o x).mul_const (odds k x z)).sub (b.mul_const (k 0))).congr_deriv ?_
    rw [z0]; field_simp; ring
  | running x =>
    simp only [rowHess, rowGrad, smul_dotProduct, oddsVec_dot, smul_eq_mul, smul_mulVec, dotProduct_smul, outer]
    refine ((HasDerivAt.comp (0 : ℝ) (h₂ := ratio) (hasDeriv_ratio _) (o x).neg).mul_const (odds k x z)).congr_deriv ?_
    simp only [Pi.neg_apply, z0]; ring
  | failedBy x =>
    simp only [rowHess, rowGrad, smul_dotProduct, oddsVec_dot, smul_eq_mul, smul_mulVec, dotProduct_smul, outer]
    refine ((HasDerivAt.comp (0 : ℝ) (h₂ := ratio) (hasDeriv_ratio _) (o x)).neg.mul_const (odds k x z)).congr_deriv ?_
    simp only [z0]; ring
  | failedBetween x y =>
    simp only [rowHess, rowGrad, sub_dotProduct, smul_dotProduct, oddsVec_dot, smul_eq_mul, add_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, outer]
    obtain ⟨-, d1, d2, -, -⟩ := normal_between_slopes (by simp only [z0]; exact odds_lt hb hr z) (o x) (o y)
    refine ((d1.mul_const (odds k x z)).sub (d2.mul_const (odds k y z))).congr_deriv ?_
    simp only [z0]; ring

/-- The second slope along `h`. -/
lemma row_quad (row : SeenRow p) (θ h : Fin (p + 2) → ℝ) : h ⬝ᵥ (rowHess row θ *ᵥ h) = rowBend row θ h := by
  obtain ⟨seen, n, z⟩ := row
  cases seen <;> simp only [rowHess, rowBend, add_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, outer, sub_dotProduct, oddsVec_dot, single_dotProduct, smul_eq_mul, one_mul, gapBend] <;> ring

lemma row_symm (row : SeenRow p) (θ : Fin (p + 2) → ℝ) : (rowHess row θ).IsHermitian := by
  have one : ∀ (c : ℝ) (r : Fin (p + 2) → ℝ), (c • vecMulVec r r)ᴴ = c • vecMulVec r r := fun c r => by
    ext i j; simp [vecMulVec_apply, mul_comm]
  have one' : ∀ (r : Fin (p + 2) → ℝ), (vecMulVec r r)ᴴ = vecMulVec r r := fun r => by simpa using one 1 r
  obtain ⟨seen, n, z⟩ := row
  cases seen <;> simp only [IsHermitian, rowHess, conjTranspose_add, one, one']

lemma rowBend_nonneg {row : SeenRow p} (hr : row.Legal) {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) (h : Fin (p + 2) → ℝ) : 0 ≤ rowBend row θ h := by
  obtain ⟨seen, n, z⟩ := row
  obtain ⟨-, hr⟩ := hr
  cases seen with
  | failedAt x => simp only [rowBend]; positivity
  | running x => exact mul_nonneg (psiBend_pos _).le (sq_nonneg _)
  | failedBy x => exact mul_nonneg (psiBend_pos _).le (sq_nonneg _)
  | failedBetween x y =>
    have l := odds_lt hb hr z
    have := p1_pos l; have := p2_pos l; have := e1_pos l; have := e2_pos l
    simp only [rowBend, gapBend]; positivity

/-- It is 0 only where the direction changes nothing that the row speaks of. -/
lemma rowBend_zero {row : SeenRow p} (hr : row.Legal) {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) {h : Fin (p + 2) → ℝ} (h0 : rowBend row θ h = 0) :
    match row.seen with
    | .failedAt x => odds h x row.z = 0 ∧ h 0 = 0
    | .running x => odds h x row.z = 0
    | .failedBy x => odds h x row.z = 0
    | .failedBetween x y => odds h x row.z = 0 ∧ odds h y row.z = 0 := by
  obtain ⟨seen, n, z⟩ := row
  obtain ⟨-, hr⟩ := hr
  cases seen with
  | failedAt x =>
    simp only [rowBend] at h0 ⊢
    have a : 0 < (θ 0)⁻¹ ^ 2 := by positivity
    have b := sq_nonneg (odds h x z)
    have c := mul_nonneg a.le (sq_nonneg (h 0))
    exact ⟨pow_eq_zero_iff two_ne_zero |>.1 (by linarith), pow_eq_zero_iff two_ne_zero |>.1 ((mul_eq_zero.1 (by linarith : (θ 0)⁻¹ ^ 2 * h 0 ^ 2 = 0)).resolve_left a.ne')⟩
  | running x => exact pow_eq_zero_iff two_ne_zero |>.1 ((mul_eq_zero.1 h0).resolve_left (psiBend_pos _).ne')
  | failedBy x => exact pow_eq_zero_iff two_ne_zero |>.1 ((mul_eq_zero.1 h0).resolve_left (psiBend_pos _).ne')
  | failedBetween x y =>
    have l := odds_lt hb hr z
    have a := mul_pos (p1_pos l) (e1_pos l)
    have b := mul_pos (p2_pos l) (e2_pos l)
    have c := mul_pos (p1_pos l) (p2_pos l)
    simp only [rowBend, gapBend] at h0 ⊢
    have a' := mul_nonneg a.le (sq_nonneg (odds h x z))
    have b' := mul_nonneg b.le (sq_nonneg (odds h y z))
    have c' := mul_nonneg c.le (sq_nonneg (odds h y z - odds h x z))
    exact ⟨pow_eq_zero_iff two_ne_zero |>.1 ((mul_eq_zero.1 (by linarith)).resolve_left a.ne'), pow_eq_zero_iff two_ne_zero |>.1 ((mul_eq_zero.1 (by linarith)).resolve_left b.ne')⟩

lemma contDiff_bell : ContDiff ℝ 1 bell := by unfold bell; fun_prop

lemma contDiff_area : ContDiff ℝ 1 area := by
  refine contDiff_one_iff_deriv.2 ⟨fun x => (hasDeriv_area x).differentiableAt, ?_⟩
  rw [show deriv area = bell from funext fun x => (hasDeriv_area x).deriv]; exact continuous_bell

lemma contDiff_ratio : ContDiff ℝ 1 ratio := contDiff_bell.div contDiff_area fun v => (area_pos v).ne'

lemma contDiff_psiBend : ContDiff ℝ 1 psiBend := contDiff_ratio.mul (contDiff_id.add contDiff_ratio)

lemma contDiff_odds (x : ℝ) (z : Fin p → ℝ) : ContDiff ℝ 1 fun θ : Fin (p + 2) → ℝ => odds θ x z := by
  simp only [← oddsVec_dot, dotProduct]; fun_prop

lemma row_smooth {row : SeenRow p} (hr : row.Legal) {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) :
    (∀ i, ContDiffAt ℝ 1 (fun x => rowGrad row x i) θ) ∧ ∀ i j, ContDiffAt ℝ 1 (fun x => rowHess row x i j) θ := by
  obtain ⟨seen, n, z⟩ := row
  obtain ⟨-, hr⟩ := hr
  have o := fun x => (contDiff_odds x z).contDiffAt (x := θ)
  have b : ContDiffAt ℝ 1 (fun θ : Fin (p + 2) → ℝ => (θ 0)⁻¹) θ := by
    have a : ContDiffAt ℝ 1 (fun θ : Fin (p + 2) → ℝ => θ 0) θ := by fun_prop
    exact a.inv hb.ne'
  cases seen with
  | failedAt x =>
    refine ⟨fun i => ?_, fun i j => ?_⟩
    · exact ((o x).mul contDiffAt_const).sub (b.mul contDiffAt_const)
    · exact contDiffAt_const.add ((b.pow 2).mul contDiffAt_const)
  | running x => exact ⟨fun i => (contDiff_ratio.contDiffAt.comp θ (o x).neg).mul contDiffAt_const, fun i j => (contDiff_psiBend.contDiffAt.comp θ (o x).neg).mul contDiffAt_const⟩
  | failedBy x => exact ⟨fun i => (contDiff_ratio.contDiffAt.comp θ (o x)).neg.mul contDiffAt_const, fun i j => (contDiff_psiBend.contDiffAt.comp θ (o x)).mul contDiffAt_const⟩
  | failedBetween x y =>
    have P := (mass_pos (odds_lt hb hr z)).ne'
    have cm : ContDiffAt ℝ 1 (fun θ => mass (odds θ x z) (odds θ y z)) θ := (contDiff_area.contDiffAt.comp θ (o y)).sub (contDiff_area.contDiffAt.comp θ (o x))
    have c1 : ContDiffAt ℝ 1 (fun θ => p1 (odds θ x z) (odds θ y z)) θ := (contDiff_bell.contDiffAt.comp θ (o x)).div cm P
    have c2 : ContDiffAt ℝ 1 (fun θ => p2 (odds θ x z) (odds θ y z)) θ := (contDiff_bell.contDiffAt.comp θ (o y)).div cm P
    have c3 : ContDiffAt ℝ 1 (fun θ => e1 (odds θ x z) (odds θ y z)) θ := (c1.sub c2).sub (o x)
    have c4 : ContDiffAt ℝ 1 (fun θ => e2 (odds θ x z) (odds θ y z)) θ := (o y).sub (c1.sub c2)
    refine ⟨fun i => (c1.mul contDiffAt_const).sub (c2.mul contDiffAt_const), fun i j => ?_⟩
    exact (((c1.mul c3).mul contDiffAt_const).add ((c2.mul c4).mul contDiffAt_const)).add ((c1.mul c2).mul contDiffAt_const)

lemma row_cont {row : SeenRow p} (hr : row.Legal) {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) : ContinuousAt (rowVal row) θ := by
  obtain ⟨seen, n, z⟩ := row
  obtain ⟨-, hr⟩ := hr
  have o := fun x => (contDiff_odds x z).continuous.continuousAt (x := θ)
  have cpsi : Continuous psi := continuous_iff_continuousAt.2 fun v => (hasDeriv_psi v).continuousAt
  cases seen with
  | failedAt x => exact (((o x).pow 2).div_const 2).sub ((continuous_apply (0 : Fin (p + 2))).continuousAt.log hb.ne')
  | running x => exact cpsi.continuousAt.comp (o x).neg
  | failedBy x => exact cpsi.continuousAt.comp (o x)
  | failedBetween x y =>
    have P := div_pos (mass_pos (odds_lt hb hr z)) allArea_pos
    have ca : Continuous area := contDiff_area.continuous
    exact ((((ca.continuousAt.comp (o y)).sub (ca.continuousAt.comp (o x))).div_const allArea).log P.ne').neg

lemma fall_quad (D : ι → SeenRow p) (θ h : Fin (p + 2) → ℝ) : h ⬝ᵥ ((fallOf D).H θ *ᵥ h) = ∑ i, (D i).n * rowBend (D i) θ h := by
  simp only [fallOf, sum_mulVec, dotProduct_sum, smul_mulVec, dotProduct_smul, row_quad, smul_eq_mul]

/-- Where `H` is positive definite at one place the rows determine the unknowns. -/
lemma determine_of_posDef {θ : Fin (p + 2) → ℝ} (hH : ((fallOf D).H θ).PosDef) : RowsDetermine D := by
  intro h hh
  by_contra h0
  have pos : 0 < h ⬝ᵥ ((fallOf D).H θ *ᵥ h) := by simpa using hH.dotProduct_mulVec_pos h0
  rw [fall_quad] at pos
  refine pos.ne' (Finset.sum_eq_zero fun i _ => ?_)
  have hi := hh i
  simp only [rowBend]
  cases hs : (D i).seen <;> simp only [hs] at hi ⊢
  · rw [hi.1, hi.2]; ring
  · rw [hi]; ring
  · rw [hi]; ring
  · rw [hi.1, hi.2, gapBend]; ring

/-- `F` of the page is a `Fall` that is smooth, with `H` positive definite where the rows determine the unknowns. -/
theorem fallOf_smooth (hD : ∀ i, (D i).Legal) (hd : RowsDetermine D) : (fallOf D).Smooth where
  d1 θ hθ h := by
    rw [dom_iff] at hθ
    simp only [fallOf, sum_dotProduct, smul_dotProduct, smul_eq_mul]
    exact HasDerivAt.fun_sum fun i _ => (row_d1 (hD i) hθ h).const_mul (D i).n
  d2 θ hθ h k := by
    rw [dom_iff] at hθ
    simp only [fallOf, sum_dotProduct, smul_dotProduct, smul_eq_mul, sum_mulVec, dotProduct_sum, smul_mulVec, dotProduct_smul]
    exact HasDerivAt.fun_sum fun i _ => (row_d2 (hD i) hθ h k).const_mul (D i).n
  cg θ hθ j := by
    rw [dom_iff] at hθ
    simp only [fallOf, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    exact ContDiffAt.sum fun i _ => contDiffAt_const.mul ((row_smooth (hD i) hθ).1 j)
  cH θ hθ j k := by
    rw [dom_iff] at hθ
    simp only [fallOf, Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]
    exact ContDiffAt.sum fun i _ => contDiffAt_const.mul ((row_smooth (hD i) hθ).2 j k)
  cG θ hθ := by
    rw [dom_iff] at hθ
    exact (tendsto_finsetSum _ fun i _ => ((row_cont (hD i) hθ).const_mul (D i).n)).mono_left nhdsWithin_le_nhds
  pos θ hθ := by
    rw [dom_iff] at hθ
    refine Matrix.PosDef.of_dotProduct_mulVec_pos ?_ fun h h0 => ?_
    · simp only [fallOf, IsHermitian, conjTranspose_sum, conjTranspose_smul, star_trivial]
      exact Finset.sum_congr rfl fun i _ => by rw [(row_symm (D i) θ).eq]
    · rw [star_trivial, fall_quad]
      have nn := fun i => mul_nonneg (hD i).1.le (rowBend_nonneg (hD i) hθ h)
      refine lt_of_le_of_ne (Finset.sum_nonneg fun i _ => nn i) fun e => h0 (hd h fun i => ?_)
      have := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => nn i).1 e.symm i (Finset.mem_univ i)
      exact rowBend_zero (hD i) hθ ((mul_eq_zero.1 this).resolve_left (hD i).1.ne')

/-! ## Theorem 1 -/

/-- `F` is convex, whatever the rows determine. -/
lemma fallOf_convex (hD : ∀ i, (D i).Legal) : ConvexOn ℝ {θ : Fin (p + 2) → ℝ | 0 < θ 0} (fallOf D).G := by
  have hc : Convex ℝ {θ : Fin (p + 2) → ℝ | 0 < θ 0} := by
    have := (fallOf D).convex_dom
    have e : (fallOf D).Dom = {θ : Fin (p + 2) → ℝ | 0 < θ 0} := by ext θ; exact dom_iff D θ
    rwa [e] at this
  suffices one : ∀ i, ConvexOn ℝ {θ : Fin (p + 2) → ℝ | 0 < θ 0} (rowVal (D i)) by
    refine ⟨hc, fun x hx y hy a b ha hb hab => ?_⟩
    simp only [fallOf, smul_eq_mul, Finset.mul_sum]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    have := mul_le_mul_of_nonneg_left ((one i).2 hx hy ha hb hab) (hD i).1.le
    simp only [smul_eq_mul] at this; linarith
  intro i
  -- along the line between two places
  refine ⟨hc, fun x hx y hy a b ha hb hab => ?_⟩
  have hx : 0 < x 0 := hx
  have hy : 0 < y 0 := hy
  obtain rfl : a = 1 - b := by linarith
  have mem : ∀ t ∈ Icc (0 : ℝ) 1, 0 < (x + t • (y - x)) 0 := fun t ht => by
    simp only [Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
    nlinarith [mul_nonneg ht.1 hy.le, mul_nonneg (sub_nonneg.2 ht.2) hx.le, ht.1, ht.2, mul_pos hx hy]
  have shift : ∀ (f : (Fin (p + 2) → ℝ) → ℝ) (f' t : ℝ), HasDerivAt (fun s : ℝ => f (x + t • (y - x) + s • (y - x))) f' 0 → HasDerivAt (fun s : ℝ => f (x + s • (y - x))) f' t := fun f f' t h => by
    have b : HasDerivAt (fun s : ℝ => s - t) 1 t := (hasDerivAt_id t).sub_const t
    have c := HasDerivAt.comp t (h₂ := fun s : ℝ => f (x + t • (y - x) + s • (y - x))) (by rw [sub_self]; exact h) b
    rw [mul_one] at c
    refine c.congr_of_eventuallyEq (Eventually.of_forall fun s => ?_)
    simp only [Function.comp]; congr 1; module
  have d1 := fun t ht => shift (rowVal (D i)) _ t (row_d1 (hD i) (mem t ht) (y - x))
  have d2 := fun t ht => shift (fun θ => rowGrad (D i) θ ⬝ᵥ (y - x)) _ t (row_d2 (hD i) (mem t ht) (y - x) (y - x))
  have cv : ConvexOn ℝ (Icc 0 1) fun t : ℝ => rowVal (D i) (x + t • (y - x)) :=
    convexOn_of_hasDerivWithinAt2_nonneg (convex_Icc 0 1) (fun t ht => (d1 t ht).continuousAt.continuousWithinAt) (fun t ht => (d1 t (interior_subset ht)).hasDerivWithinAt)
      (fun t ht => (d2 t (interior_subset ht)).hasDerivWithinAt) fun t ht => by rw [row_quad]; exact rowBend_nonneg (hD i) (mem t (interior_subset ht)) _
  have k := cv.2 (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) ha hb hab
  simp only [smul_eq_mul, mul_zero, mul_one, zero_add, zero_smul, add_zero, one_smul, add_sub_cancel] at k
  have e : (1 - b) • x + b • y = x + b • (y - x) := by module
  rw [e]; exact k

/-- `(s, k)` is a best answer: no other spread and mean are more likely. -/
def IsNormBest (D : ι → SeenRow p) (s : ℝ) (k : ℝ × (Fin p → ℝ)) : Prop := 0 < s ∧ ∀ s' k', 0 < s' → normLik D s' k' ≤ normLik D s k

lemma normal_best_iff_lowest {s : ℝ} (hs : 0 < s) (k : ℝ × (Fin p → ℝ)) : IsNormBest D s k ↔ (fallOf D).Lowest (toLine s k) := by
  have pos := LS.toLine_pos hs k
  constructor
  · intro h
    refine ⟨(dom_iff D _).2 pos, fun θ hθ => ?_⟩
    rw [dom_iff] at hθ
    have := h.2 (1 / θ 0) (-θ 1 / θ 0, fun i => -θ i.succ.succ / θ 0) (by positivity)
    rw [← lineNormLik_toLine D hs, lineNormLik_eq pos] at this
    have e := lineNormLik_eq (D := D) hθ
    rw [lineNormLik] at e; linarith
  · intro h
    refine ⟨hs, fun s' k' hs' => ?_⟩
    have pos' := LS.toLine_pos hs' k'
    rw [← lineNormLik_toLine D hs, ← lineNormLik_toLine D hs', lineNormLik_eq pos, lineNormLik_eq pos']
    linarith [h.2 _ ((dom_iff D _).2 pos')]

lemma normal_exists_best_iff : (∃ s k, IsNormBest D s k) ↔ ∃ θ, (fallOf D).Lowest θ := by
  constructor
  · rintro ⟨s, k, h⟩; exact ⟨_, (normal_best_iff_lowest h.1 k).1 h⟩
  · rintro ⟨θ, h⟩
    have hθ := (dom_iff D θ).1 h.1
    exact ⟨1 / θ 0, (-θ 1 / θ 0, fun i => -θ i.succ.succ / θ 0), (normal_best_iff_lowest (by positivity) _).2 (by rwa [LS.toLine_surj hθ])⟩

/-- **Theorem 1** of normal_direct.rst. Minus the log-likelihood is convex in the numbers of the line, `b > 0`; strictly, if the rows determine the unknowns. -/
theorem normal_convex (hD : ∀ i, (D i).Legal) :
    ConvexOn ℝ {θ : Fin (p + 2) → ℝ | 0 < θ 0} (fun θ => -lineNormLik D θ) ∧ (RowsDetermine D → StrictConvexOn ℝ {θ : Fin (p + 2) → ℝ | 0 < θ 0} (fun θ => -lineNormLik D θ)) := by
  have e : (fallOf D).Dom = {θ : Fin (p + 2) → ℝ | 0 < θ 0} := by ext θ; exact dom_iff D θ
  constructor
  · refine ((fallOf_convex hD).add_const (∑ i, (D i).n * rowConst (D i))).congr fun θ hθ => ?_
    rw [Pi.add_apply, lineNormLik_eq hθ]; ring
  · intro hd
    have := (fallOf_smooth hD hd).strictConvexOn
    rw [e] at this
    refine (this.add_const (∑ i, (D i).n * rowConst (D i))).congr fun θ hθ => ?_
    rw [Pi.add_apply, lineNormLik_eq hθ]; ring

/-- **Theorem 1** of normal_direct.rst: the Normal has one best answer at most, if the rows determine the unknowns. -/
theorem normal_one_best (hD : ∀ i, (D i).Legal) (hd : RowsDetermine D) {s s' : ℝ} {k k' : ℝ × (Fin p → ℝ)} (h : IsNormBest D s k) (h' : IsNormBest D s' k') : s = s' ∧ k = k' :=
  LS.toLine_inj h.1 h'.1 ((fallOf_smooth hD hd).one_lowest ((normal_best_iff_lowest h.1 k).1 h) ((normal_best_iff_lowest h'.1 k').1 h'))

/-- Without covariates, as the page says it: the rows determine the unknowns if and only if two different ages are among them (a unit that failed between two has two), or a failure at a known age. -/
theorem normal_determine_iff {D : ι → SeenRow 0} (hD : ∀ i, (D i).Legal) :
    RowsDetermine D ↔ (∃ i x, (D i).seen = .failedAt x) ∨ ∃ i j, ∃ x ∈ (D i).ages, ∃ y ∈ (D j).ages, x ≠ y := by
  have agree : ∀ (h : Fin (0 + 2) → ℝ) x, odds h x (0 : Fin 0 → ℝ) = h 0 * x + h 1 := fun h x => by simp [odds]
  have z0 : ∀ i, (D i).z = 0 := fun i => Subsingleton.elim _ _
  constructor
  · intro hd
    by_contra hcon
    push Not at hcon
    obtain ⟨c1, c2⟩ := hcon
    -- all rows speak of one age `t`, or there are none
    obtain ⟨t, ht⟩ : ∃ t, ∀ i, ∀ x ∈ (D i).ages, x = t := by
      by_cases hne : ∃ i, ∃ x, x ∈ (D i).ages
      · obtain ⟨i, x, hx⟩ := hne; exact ⟨x, fun j y hy => c2 j i y hy x hx⟩
      · push Not at hne; exact ⟨0, fun i x hx => absurd hx (hne i x)⟩
    have := hd ![1, -t] fun i => by
      have hi := ht i
      have hl := (hD i).2
      rw [z0 i]
      unfold SeenRow.ages at hi
      cases hs : (D i).seen <;> simp only [hs] at hi hl ⊢ <;> simp only [agree]
      · exact absurd hs (c1 i _)
      · rename_i x; have := hi x (by simp); simp [this]
      · rename_i x; have := hi x (by simp); simp [this]
      · have a := hi _ (List.mem_cons_self ..); have b := hi _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))
        rw [a, b] at hl; exact absurd hl (lt_irrefl _)
    have := congrFun this 0
    simp at this
  · intro h u hu
    have eq : ∀ i, ∀ x ∈ (D i).ages, u 0 * x + u 1 = 0 := fun i x hx => by
      have hi := hu i
      rw [z0 i] at hi
      unfold SeenRow.ages at hx
      cases hs : (D i).seen <;> simp only [hs, agree] at hi hx <;> simp at hx
      · rw [hx]; exact hi.1
      · rw [hx]; exact hi
      · rw [hx]; exact hi
      · rcases hx with rfl | rfl
        · exact hi.1
        · exact hi.2
    rcases h with ⟨i, x, hx⟩ | ⟨i, j, x, hx, y, hy, hne⟩
    · have hi := hu i
      rw [z0 i] at hi
      simp only [hx, agree] at hi
      exact ext_two hi.2 (by have := hi.1; rw [hi.2] at this; linarith)
    · have a := eq i x hx
      have b := eq j y hy
      have : u 0 * (x - y) = 0 := by linarith
      have u0 := (mul_eq_zero.1 this).resolve_right (sub_ne_zero.2 hne)
      exact ext_two u0 (by rw [u0] at a; linarith)

end Surpyval.NormalDirectRows

#print axioms Surpyval.NormalDirectRows.lineNormLik_eq
#print axioms Surpyval.NormalDirectRows.normal_convex
#print axioms Surpyval.NormalDirectRows.normal_one_best
#print axioms Surpyval.NormalDirectRows.normal_determine_iff
