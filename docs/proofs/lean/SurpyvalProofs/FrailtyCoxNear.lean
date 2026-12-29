import SurpyvalProofs.FrailtyNear
import SurpyvalProofs.FrailtyLaplace
import Mathlib.LinearAlgebra.Matrix.SchurComplement

/-!
# The Cox fit with a gamma frailty: the numbers of the ceilings

The text after Theorems 11 and 12 of `docs/proofs/frailty.rst`.
-/

open Real Set Filter Topology Matrix
open Surpyval.FrailtyCox Surpyval.FrailtyCoxFit Surpyval.FrailtyNear Surpyval.FrailtyLaplace

namespace Surpyval.FrailtyCoxNear

set_option linter.unusedSectionVars false

variable {υ τ γ χ : Type*} [DecidableEq υ] [Fintype τ] [Fintype γ] [DecidableEq γ] [Fintype χ] (d : Cox υ τ γ χ)

/-! ## The number `R` of Lemma 3 -/

/-- Minus the second slope of the brackets of `P(ν)` along `(v, w)`, at the distance `s`. -/
noncomputable def coxBend (β v : χ → ℝ) (ω w : γ → ℝ) (ν s : ℝ) : ℝ :=
  ∑ t, ∑ j ∈ Finset.range (d.failed t).card, spread (d.risk t) (fun i => d.weight t j i * exp (d.pred β ω i)) (d.pred v w) s +
    ν * ∑ g, w g ^ 2 * exp (ω g + s * w g)

/-- **The number `R`** for the brackets of Theorem 11. Along `(v, w)`, with `ρ` at least the size of `z ⬝ᵥ v + w_g` for each
unit at risk and `2 ρ` at least that of each `w_g`, minus the second slope is at every `s ≥ 0` at least `exp (-2 ρ s)` times
what it is at 0. The first two claims say that `coxBend` is that slope. -/
theorem cox_falloff (β v : χ → ℝ) (ω w : γ → ℝ) {ν ρ : ℝ} (hν : 0 ≤ ν) (h1 : ∀ t, ∀ i ∈ d.risk t, |d.pred v w i| ≤ ρ)
    (h2 : ∀ g, |w g| ≤ 2 * ρ) :
    ∃ q : ℝ → ℝ, ∀ s, HasDerivAt (fun s : ℝ => coxP d (β + s • v) (ω + s • w) ν) (q s) s ∧
      HasDerivAt q (-coxBend d β v ω w ν s) s ∧
      (0 ≤ s → coxBend d β v ω w ν 0 * exp (-(2 * ρ * s)) ≤ coxBend d β v ω w ν s) := by
  have wp (t : τ) (j : ℕ) (hj : j ∈ Finset.range (d.failed t).card) :
      ∀ i ∈ d.risk t, 0 < d.weight t j i * exp (d.pred β ω i) := fun i _ =>
    mul_pos (weight_pos d t (Finset.mem_range.mp hj) i) (exp_pos _)
  have line (s : ℝ) (i : υ) : d.pred (β + s • v) (ω + s • w) i = d.pred β ω i + s * d.pred v w i := by
    unfold Cox.pred; rw [dotProduct_add, dotProduct_smul]
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  have den (s : ℝ) (t : τ) (j : ℕ) : d.denom (d.pred (β + s • v) (ω + s • w)) t j =
      pow_sum (d.risk t) (fun i => d.weight t j i * exp (d.pred β ω i)) (d.pred v w) 0 s := by
    unfold Cox.denom pow_sum
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [line, exp_add, pow_zero, mul_one, mul_comm s, mul_assoc]
  refine ⟨fun s => ∑ t, (∑ i ∈ d.failed t, d.pred v w i - ∑ j ∈ Finset.range (d.failed t).card,
      pow_sum (d.risk t) (fun i => d.weight t j i * exp (d.pred β ω i)) (d.pred v w) 1 s /
        pow_sum (d.risk t) (fun i => d.weight t j i * exp (d.pred β ω i)) (d.pred v w) 0 s) -
      ν * ∑ g, (w g * exp (ω g + s * w g) - w g), fun s => ⟨?_, ?_, fun hs => ?_⟩⟩
  · unfold coxP Cox.PL Cox.partialLik Cox.term
    simp only [den]
    refine (HasDerivAt.fun_sum fun t _ => (HasDerivAt.fun_sum fun i _ => ?_).fun_sub (HasDerivAt.fun_sum fun j hj =>
      (log_sum_deriv (wp t j hj) (risk_nonempty d t) s).1)).fun_sub (HasDerivAt.const_mul ν ?_)
    · simp only [line]
      exact (((hasDerivAt_id' s).mul_const _).const_add _).congr_deriv (one_mul _)
    · unfold pen
      refine HasDerivAt.fun_sum fun g _ => ?_
      have l : HasDerivAt (fun s : ℝ => (ω + s • w) g) (w g) s := by
        simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
        exact (((hasDerivAt_id' s).mul_const _).const_add _).congr_deriv (one_mul _)
      exact ((l.exp.sub_const 1).fun_sub l).congr_deriv (by simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring)
  · refine ((HasDerivAt.fun_sum fun t _ => (HasDerivAt.fun_sum fun j hj =>
      (log_sum_deriv (wp t j hj) (risk_nonempty d t) s).2).const_sub _).fun_sub ((HasDerivAt.fun_sum fun g _ =>
        ((((((hasDerivAt_id' s).mul_const (w g)).const_add (ω g)).exp).const_mul (w g)).sub_const (w g))).const_mul ν)).congr_deriv ?_
    unfold coxBend
    rw [neg_add, ← Finset.sum_neg_distrib, sub_eq_add_neg]
    congr 3
    exact Finset.sum_congr rfl fun g _ => by ring
  · unfold coxBend
    rw [add_mul, Finset.sum_mul, mul_assoc ν, Finset.sum_mul]
    refine add_le_add (Finset.sum_le_sum fun t _ => ?_) (mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun g _ => ?_) hν)
    · rw [Finset.sum_mul]
      exact Finset.sum_le_sum fun j hj => spread_falloff (wp t j hj) (risk_nonempty d t) (h1 t) hs
    · rw [zero_mul, add_zero, mul_assoc, ← exp_add]
      refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (sq_nonneg _)
      have := mul_le_mul_of_nonneg_left ((neg_le_neg (h2 g)).trans (neg_abs_le _)) hs
      linarith

/-! ## The length of a row -/

section
variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

/-- The largest value of a row over the directions of length 1. -/
lemma row_length {M : Matrix n n ℝ} (hM : M.PosDef) (y v : n → ℝ) :
    (y ⬝ᵥ v) ^ 2 ≤ (y ⬝ᵥ (M⁻¹ *ᵥ y)) * (v ⬝ᵥ (M *ᵥ v)) := by
  have inv : M * M⁻¹ = 1 := Matrix.mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det M).mp hM.isUnit)
  obtain ⟨u, hu⟩ : ∃ u, u = M⁻¹ *ᵥ y := ⟨_, rfl⟩
  have hy : M *ᵥ u = y := by rw [hu, Matrix.mulVec_mulVec, inv, Matrix.one_mulVec]
  have sym (a b : n → ℝ) : a ⬝ᵥ (M *ᵥ b) = b ⬝ᵥ (M *ᵥ a) := by
    have t : Mᵀ = M := by have := hM.isHermitian; rwa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] at this
    rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, t, dotProduct_comm]
  have nn (a : n → ℝ) : 0 ≤ a ⬝ᵥ (M *ᵥ a) := by simpa using hM.posSemidef.dotProduct_mulVec_nonneg a
  rw [← hu]
  have e1 : y ⬝ᵥ u = u ⬝ᵥ (M *ᵥ u) := by rw [hy, dotProduct_comm]
  have e2 : y ⬝ᵥ v = u ⬝ᵥ (M *ᵥ v) := by rw [sym, hy, dotProduct_comm]
  rw [e1, e2]
  have q (t : ℝ) : 0 ≤ (v ⬝ᵥ (M *ᵥ v)) * (t * t) + (2 * (u ⬝ᵥ (M *ᵥ v))) * t + u ⬝ᵥ (M *ᵥ u) := by
    have := nn (u + t • v)
    simp only [Matrix.mulVec_add, Matrix.mulVec_smul, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul,
      smul_eq_mul] at this
    rw [sym v u] at this
    linarith
  have := discrim_le_zero q
  unfold discrim at this
  nlinarith

/-- An entry on the diagonal of the inverse, for a matrix that is at least a diagonal one. -/
lemma inv_diag_le {C : Matrix m m ℝ} (hC : C.PosDef) {c : m → ℝ} (hc : ∀ g, 0 < c g)
    (h : ∀ v, ∑ g, c g * v g ^ 2 ≤ v ⬝ᵥ (C *ᵥ v)) (g : m) : C⁻¹ g g ≤ 1 / c g := by
  have inv : C * C⁻¹ = 1 := Matrix.mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det C).mp hC.isUnit)
  obtain ⟨u, hu⟩ : ∃ u, u = C⁻¹ *ᵥ Pi.single g 1 := ⟨_, rfl⟩
  have ug : u g = C⁻¹ g g := by rw [hu, Matrix.mulVec_single_one]; rfl
  have k := h u
  have e : u ⬝ᵥ (C *ᵥ u) = u g := by rw [hu, Matrix.mulVec_mulVec, inv, Matrix.one_mulVec, dotProduct_single, mul_one]
  rw [e] at k
  have one : c g * u g ^ 2 ≤ u g :=
    (Finset.single_le_sum (f := fun g => c g * u g ^ 2) (fun g _ => mul_nonneg (hc g).le (sq_nonneg _)) (Finset.mem_univ g)).trans k
  rw [← ug, le_div_iff₀ (hc g)]
  have cg := hc g
  by_contra hcon
  push Not at hcon
  have p : 0 < u g := by by_contra hn; push Not at hn; nlinarith
  nlinarith

/-- **The second derivative need not be inverted.** For `M` of the blocks `A`, `B` and `C`, with `S = A - Bᵀ C⁻¹ B`, the
length of the row `(z, e_g)` is `(C⁻¹)_gg + s ⬝ᵥ S⁻¹ s`, `s = z - Bᵀ C⁻¹ e_g`; and if `C` is at least the diagonal matrix
of the `c g`, at most `1 / c g + s ⬝ᵥ S⁻¹ s`. -/
theorem row_by_blocks {A : Matrix n n ℝ} {B : Matrix m n ℝ} {C : Matrix m m ℝ} (hM : (Matrix.fromBlocks A Bᵀ B C).PosDef)
    (hC : C.PosDef) (hS : IsUnit (A - Bᵀ * C⁻¹ * B)) {c : m → ℝ} (hc : ∀ g, 0 < c g)
    (h : ∀ v, ∑ g, c g * v g ^ 2 ≤ v ⬝ᵥ (C *ᵥ v)) (z : n → ℝ) (g : m) :
    let y : n ⊕ m → ℝ := Sum.elim z (Pi.single g 1)
    let s := z - Bᵀ *ᵥ (C⁻¹ *ᵥ Pi.single g 1)
    y ⬝ᵥ ((Matrix.fromBlocks A Bᵀ B C)⁻¹ *ᵥ y) = C⁻¹ g g + s ⬝ᵥ ((A - Bᵀ * C⁻¹ * B)⁻¹ *ᵥ s) ∧
      y ⬝ᵥ ((Matrix.fromBlocks A Bᵀ B C)⁻¹ *ᵥ y) ≤ 1 / c g + s ⬝ᵥ ((A - Bᵀ * C⁻¹ * B)⁻¹ *ᵥ s) := by
  intro y s
  obtain ⟨M, hMe⟩ : ∃ M, M = Matrix.fromBlocks A Bᵀ B C := ⟨_, rfl⟩
  rw [← hMe] at hM ⊢
  have invC : C * C⁻¹ = 1 := Matrix.mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det C).mp hC.isUnit)
  have invM : M⁻¹ * M = 1 := Matrix.nonsing_inv_mul _ ((Matrix.isUnit_iff_isUnit_det M).mp hM.isUnit)
  have invS : (A - Bᵀ * C⁻¹ * B) * (A - Bᵀ * C⁻¹ * B)⁻¹ = 1 := Matrix.mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).mp hS)
  have tC : C⁻¹ᵀ = C⁻¹ := by
    have t : Cᵀ = C := by have := hC.isHermitian; rwa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] at this
    rw [Matrix.transpose_nonsing_inv, t]
  obtain ⟨p, hp⟩ : ∃ p, p = (A - Bᵀ * C⁻¹ * B)⁻¹ *ᵥ s := ⟨_, rfl⟩
  obtain ⟨e, he⟩ : ∃ e : m → ℝ, e = Pi.single g 1 := ⟨_, rfl⟩
  have hSp : (A - Bᵀ * C⁻¹ * B) *ᵥ p = s := by rw [hp, Matrix.mulVec_mulVec, invS, Matrix.one_mulVec]
  -- the solution
  have sol : M *ᵥ (Sum.elim p (C⁻¹ *ᵥ (e - B *ᵥ p))) = y := by
    rw [hMe, Matrix.fromBlocks_mulVec]
    have r2 : B *ᵥ p + C *ᵥ (C⁻¹ *ᵥ (e - B *ᵥ p)) = e := by
      rw [Matrix.mulVec_mulVec _ C C⁻¹, invC, Matrix.one_mulVec]; abel
    have r1 : A *ᵥ p + Bᵀ *ᵥ (C⁻¹ *ᵥ (e - B *ᵥ p)) = z := by
      have k : A *ᵥ p - Bᵀ *ᵥ (C⁻¹ *ᵥ (B *ᵥ p)) = s := by
        rw [← hSp, Matrix.sub_mulVec, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]
      rw [Matrix.mulVec_sub, Matrix.mulVec_sub, add_sub, add_sub_right_comm, k]
      change z - Bᵀ *ᵥ (C⁻¹ *ᵥ Pi.single g 1) + _ = z
      rw [he]; abel
    simp only [Sum.elim_comp_inl, Sum.elim_comp_inr]
    rw [r1, r2, he]
  have val : y ⬝ᵥ (M⁻¹ *ᵥ y) = C⁻¹ g g + s ⬝ᵥ p := by
    have : M⁻¹ *ᵥ y = Sum.elim p (C⁻¹ *ᵥ (e - B *ᵥ p)) := by rw [← sol, Matrix.mulVec_mulVec, invM, Matrix.one_mulVec]
    rw [this]
    change Sum.elim z (Pi.single g 1) ⬝ᵥ _ = _
    rw [← he, sumElim_dotProduct_sumElim, Matrix.mulVec_sub, dotProduct_sub]
    have e1 : e ⬝ᵥ (C⁻¹ *ᵥ e) = C⁻¹ g g := by rw [he, single_dotProduct, one_mul, Matrix.mulVec_single_one]; rfl
    have e2 : e ⬝ᵥ (C⁻¹ *ᵥ (B *ᵥ p)) = (Bᵀ *ᵥ (C⁻¹ *ᵥ e)) ⬝ᵥ p := by
      rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, tC, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
    rw [e1, e2]
    change _ = _ + (z - Bᵀ *ᵥ (C⁻¹ *ᵥ Pi.single g 1)) ⬝ᵥ p
    rw [sub_dotProduct, he]; ring
  rw [← hp]
  exact ⟨val, by rw [val]; linarith [inv_diag_le hC hc h g]⟩

end

/-! ## After Theorem 12 -/

/-- `(1 + t) log (1 + t) - t ≤ t²`. -/
lemma log_square {t : ℝ} (ht : -1 < t) : (1 + t) * log (1 + t) - t ≤ t ^ 2 := by
  have := log_le_sub_one_of_pos (show 0 < 1 + t by linarith)
  nlinarith [mul_le_mul_of_nonneg_left this (show 0 ≤ 1 + t by linarith)]

/-- What the bound of Theorem 12 leaves above the fit without a frailty is at most `∑ r² / ν`. -/
theorem near_zero_left {ν : ℝ} (hν : 0 < ν) {r : γ → ℝ} (hr : ∀ g, 0 < ν + r g) :
    ∑ g, ((ν + r g) * log (1 + r g / ν) - r g) ≤ ∑ g, r g ^ 2 / ν := by
  refine Finset.sum_le_sum fun g _ => ?_
  have h : -1 < r g / ν := by rw [lt_div_iff₀ hν]; linarith [hr g]
  have := mul_le_mul_of_nonneg_left (log_square h) hν.le
  have e1 : ν * ((1 + r g / ν) * log (1 + r g / ν) - r g / ν) = (ν + r g) * log (1 + r g / ν) - r g := by field_simp
  have e2 : ν * (r g / ν) ^ 2 = r g ^ 2 / ν := by field_simp
  rw [e1, e2] at this; exact this

/-- `Cox` without the units of the groups in which `keep` does not hold: each group with a failure is kept. -/
def without (keep : γ → Prop) [DecidablePred keep] (hk : ∀ t, ∀ i ∈ d.failed t, keep (d.group i)) : Cox υ τ γ χ where
  risk t := (d.risk t).filter fun i => keep (d.group i)
  failed := d.failed
  sub t := fun i hi => Finset.mem_filter.mpr ⟨d.sub t hi, hk t i hi⟩
  some_failed := d.some_failed
  z := d.z
  group := d.group
  ties := d.ties

/-- `PL` depends on the effects of the units at risk alone. -/
lemma PL_congr (β : χ → ℝ) {ω ω' : γ → ℝ} (h : ∀ t, ∀ i ∈ d.risk t, ω' (d.group i) = ω (d.group i)) :
    d.PL β ω' = d.PL β ω := by
  have same (t : τ) (i : υ) (hi : i ∈ d.risk t) : d.pred β ω' i = d.pred β ω i := by
    unfold Cox.pred; rw [h t i hi]
  have den (t : τ) (j : ℕ) : d.denom (d.pred β ω') t j = d.denom (d.pred β ω) t j :=
    Finset.sum_congr rfl fun i hi => by rw [same t i hi]
  have fl (t : τ) : ∑ i ∈ d.failed t, d.pred β ω' i = ∑ i ∈ d.failed t, d.pred β ω i :=
    Finset.sum_congr rfl fun i hi => same t i (d.sub t hi)
  unfold Cox.PL Cox.partialLik Cox.term
  simp only [den, fl]

/-- **`P(0)`**: leaving units out of the risk sets only raises `PL`. So `PL` is at most that without the units of the groups
that have no failure, which does not depend on the effects of these groups. -/
theorem PL_without (keep : γ → Prop) [DecidablePred keep] (hk : ∀ t, ∀ i ∈ d.failed t, keep (d.group i))
    (β : χ → ℝ) (ω : γ → ℝ) : d.PL β ω ≤ (without d keep hk).PL β ω ∧
      ∀ ω', (∀ g, keep g → ω' g = ω g) → (without d keep hk).PL β ω' = (without d keep hk).PL β ω := by
  constructor
  · unfold Cox.PL Cox.partialLik Cox.term
    refine Finset.sum_le_sum fun t _ => sub_le_sub_left (Finset.sum_le_sum fun j hj => ?_) _
    have hj' := Finset.mem_range.mp hj
    refine log_le_log (denom_pos (without d keep hk) _ t hj') ?_
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) fun i _ _ =>
      mul_nonneg (weight_pos d t hj' i).le (exp_pos _).le
  · intro ω' h
    exact PL_congr _ β fun t i hi => h _ (Finset.mem_filter.mp hi).2

/-- `(1 + t) log (1 + t) - t` is `t² / 2` next to 0. -/
lemma log_half : Tendsto (fun t : ℝ => ((1 + t) * log (1 + t) - t) / t ^ 2) (𝓝[≠] 0) (𝓝 (1 / 2)) := by
  have b : Tendsto (fun t : ℝ => 4 * |t|) (𝓝[≠] 0) (𝓝 0) := by
    have := (continuous_abs.tendsto (0 : ℝ)).mono_left (nhdsWithin_le_nhds (s := {0}ᶜ))
    rw [abs_zero] at this
    simpa using this.const_mul 4
  have k : Tendsto (fun t : ℝ => ((1 + t) * log (1 + t) - t) / t ^ 2 - 1 / 2) (𝓝[≠] 0) (𝓝 0) := by
    refine squeeze_zero_norm' ?_ b
    have near : ∀ᶠ t : ℝ in 𝓝[≠] 0, |t| < 1 / 2 := by
      have := (continuous_abs.tendsto (0 : ℝ)).mono_left (nhdsWithin_le_nhds (s := {0}ᶜ))
      rw [abs_zero] at this
      exact this.eventually (gt_mem_nhds (by norm_num))
    filter_upwards [near, self_mem_nhdsWithin] with t ht t0
    have t0 : t ≠ 0 := t0
    have h := Real.abs_log_sub_add_sum_range_le (x := -t) (by rw [abs_neg]; linarith) 2
    norm_num [Finset.sum_range_succ] at h
    obtain ⟨E, hE⟩ : ∃ E, E = log (1 + t) - t + t ^ 2 / 2 := ⟨_, rfl⟩
    have hE' : |E| ≤ 2 * |t| ^ 3 := by
      have e : E = -t + t ^ 2 / 2 + log (1 + t) := by rw [hE]; ring
      rw [e]
      refine h.trans ?_
      rw [div_le_iff₀ (by linarith)]
      nlinarith [pow_nonneg (abs_nonneg t) 3]
    have e : ((1 + t) * log (1 + t) - t) / t ^ 2 - 1 / 2 = (-(t ^ 3 / 2) + (1 + t) * E) / t ^ 2 := by
      rw [hE]; field_simp; ring
    have a1 : |t| ^ 2 = t ^ 2 := sq_abs t
    rw [e, norm_eq_abs, abs_div, abs_of_pos (by positivity : 0 < t ^ 2), div_le_iff₀ (by positivity), ← a1]
    have a2 : |-(t ^ 3 / 2) + (1 + t) * E| ≤ |t| ^ 3 / 2 + 3 / 2 * (2 * |t| ^ 3) := by
      refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
      · rw [abs_neg, abs_div, abs_pow, abs_two]
      · rw [abs_mul]
        have : |1 + t| ≤ 3 / 2 := (abs_add_le _ _).trans (by rw [abs_one]; linarith)
        exact mul_le_mul this hE' (abs_nonneg _) (by norm_num)
    have : 0 ≤ |t| ^ 3 := by positivity
    nlinarith
  have := k.add_const (1 / 2)
  simpa using this

/-- **The slope at a variance of 0**, by `ν → ∞`: `C(ν)` and the bound of Theorem 12 together are above the fit without a
frailty by `(∑ (r_g² - D_g)) / 2` over `ν`. -/
theorem slope_near_zero (r : γ → ℝ) : Tendsto (fun ν : ℝ => ν * (coxC d ν + ∑ g, ((ν + r g) * log (1 + r g / ν) - r g))) atTop
    (𝓝 (1 / 2 * ∑ g, (r g ^ 2 - d.count g))) := by
  -- one term of `C`
  have c1 (k : ℕ) : Tendsto (fun ν : ℝ => ν * FrailtyCoxFit.one (ν + k)) atTop (𝓝 (-(1 / 2))) := by
    have top : Tendsto (fun ν : ℝ => ν + k) atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_id
    have u : Tendsto (fun ν : ℝ => (ν + k)⁻¹) atTop (𝓝[≠] 0) :=
      tendsto_nhdsWithin_iff.mpr ⟨tendsto_inv_atTop_zero.comp top, (top.eventually (eventually_gt_atTop 0)).mono fun ν h =>
        (inv_pos.mpr h).ne'⟩
    have share : Tendsto (fun ν : ℝ => 1 - k * (ν + k)⁻¹) atTop (𝓝 1) := by
      have := ((tendsto_inv_atTop_zero.comp top).const_mul (k : ℝ)).const_sub 1
      simpa using this
    have m := (share.mul (log_half.comp u)).neg
    rw [one_mul] at m
    refine m.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with ν hν
    have x0 : 0 < ν + k := by positivity
    simp only [Function.comp]
    unfold FrailtyCoxFit.one
    have l : log (ν + k + 1) - log (ν + k) = log (1 + (ν + k)⁻¹) := by
      rw [← log_div (by positivity) x0.ne']; congr 1; field_simp
    rw [l]
    obtain ⟨x, hx⟩ : ∃ x, x = ν + k := ⟨_, rfl⟩
    have e : ν = x - k := by rw [hx]; ring
    rw [← hx, e]
    rw [← hx] at x0
    field_simp; ring
  have cc : Tendsto (fun ν : ℝ => ν * coxC d ν) atTop (𝓝 (∑ g, -(d.count g / 2 : ℝ))) := by
    have m : Tendsto (fun ν : ℝ => ∑ g, ∑ k ∈ Finset.range (d.count g), ν * FrailtyCoxFit.one (ν + k)) atTop
        (𝓝 (∑ g, ∑ _k ∈ Finset.range (d.count g), (-(1 / 2) : ℝ))) :=
      tendsto_finsetSum _ fun g _ => tendsto_finsetSum _ fun k _ => c1 k
    have e : ∑ g, ∑ _k ∈ Finset.range (d.count g), (-(1 / 2) : ℝ) = ∑ g, -(d.count g / 2 : ℝ) :=
      Finset.sum_congr rfl fun g _ => by simp; ring
    rw [e] at m
    refine m.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with ν hν
    unfold coxC
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun g _ => by rw [cD_eq _ hν, Finset.mul_sum]
  have rr : Tendsto (fun ν : ℝ => ν * ∑ g, ((ν + r g) * log (1 + r g / ν) - r g)) atTop (𝓝 (∑ g, r g ^ 2 / 2)) := by
    simp only [Finset.mul_sum]
    refine tendsto_finsetSum _ fun g _ => ?_
    rcases eq_or_ne (r g) 0 with h | h
    · rw [h]; simp
    · have u : Tendsto (fun ν : ℝ => r g / ν) atTop (𝓝[≠] 0) :=
        tendsto_nhdsWithin_iff.mpr ⟨tendsto_const_nhds.div_atTop tendsto_id, (eventually_gt_atTop 0).mono fun ν hν =>
          div_ne_zero h (ne_of_gt hν)⟩
      have m := (log_half.comp u).const_mul (r g ^ 2)
      have e : r g ^ 2 * (1 / 2) = r g ^ 2 / 2 := by ring
      rw [e] at m
      refine m.congr' ?_
      filter_upwards [eventually_gt_atTop 0] with ν hν
      simp only [Function.comp]; field_simp
  have fin := cc.add rr
  have e : ∑ g, -(d.count g / 2 : ℝ) + ∑ g, r g ^ 2 / 2 = 1 / 2 * ∑ g, (r g ^ 2 - d.count g) := by
    rw [← Finset.sum_add_distrib, Finset.mul_sum]; exact Finset.sum_congr rfl fun g _ => by ring
  rw [e] at fin
  exact fin.congr fun ν => by ring

/-- *Where that is below 0 no frailty is better than any small variance*: with `β` the best coefficients without one and
`r` the failures of the groups less those expected, the criterion is below the fit without a frailty at every variance
that is small enough, for all coefficients and effects. -/
theorem none_is_better {β : χ → ℝ} (hβ : ∀ β', d.PL β' 0 ≤ d.PL β 0) (h : ∑ g, (residual d β g ^ 2 - d.count g) < 0) :
    ∀ᶠ ν : ℝ in atTop, ∀ β' ω, coxC d ν + coxP d β' ω ν < d.PL β 0 := by
  have low := (slope_near_zero d (residual d β)).eventually (gt_mem_nhds (show 1 / 2 * ∑ g, (residual d β g ^ 2 - d.count g) < 0 by
    linarith))
  have big : ∀ᶠ ν : ℝ in atTop, ∀ g, 0 < ν + residual d β g :=
    eventually_all.mpr fun g => (eventually_gt_atTop (-residual d β g)).mono fun ν hν => by linarith
  filter_upwards [low, big, eventually_gt_atTop 0] with ν h1 h2 h0 β' ω
  have k := cox_near_zero d hβ h0 h2 β' ω
  have : coxC d ν + ∑ g, ((ν + residual d β g) * log (1 + residual d β g / ν) - residual d β g) < 0 := by
    by_contra hcon
    exact absurd h1 (not_lt.mpr (mul_nonneg h0.le (not_lt.mp hcon)))
  linarith

#print axioms cox_falloff
#print axioms row_length
#print axioms row_by_blocks
#print axioms near_zero_left
#print axioms slope_near_zero
#print axioms none_is_better
#print axioms PL_without

end Surpyval.FrailtyCoxNear
