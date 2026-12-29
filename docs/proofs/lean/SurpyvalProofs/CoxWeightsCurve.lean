import SurpyvalProofs.CoxWeightsTies

/-!
# The variance of a weighted Cox model's curve: scale, the last ages, one pass

`docs/proofs/cox_weights.rst`, the variance in its two forms, and Theorems 2, 4 and 5.
-/

open Real Set Filter Topology Matrix Surpyval.CoxLogSum Surpyval.CoxRows Surpyval.CoxWeightsSetting Surpyval.CoxWeightsTies

namespace Surpyval.CoxWeightsCurve

variable {ι κ C : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype C] [DecidableEq C] {p : ℕ}

section forms
variable (s : κ → Share ι) (Z : ι → Fin p → ℝ) (w : ι → ℝ) (b : Fin p → ℝ) (cl : ι → C)

/-- the terms `a` of a cluster together -/
noncomputable def aOf (c : C) (t : ℝ) : ℝ := ∑ i with cl i = c, a s Z w b i t

/-- the terms `D` of a cluster together -/
noncomputable def dOf (c : C) : Fin p → ℝ := ∑ i with cl i = c, dfbeta s Z w b i

/-- `Σ = ∑ D D'`, the robust covariance of the coefficients -/
noncomputable def robust : Matrix (Fin p) (Fin p) ℝ := ∑ c, vecMulVec (dOf s Z w b cl c) (dOf s Z w b cl c)

/-- the variance that the page's replaces: `e^(2 β' z) {∫ dΛ / S_0 + q' Σ q}` -/
noncomputable def replaced (t : ℝ) (z : Fin p → ℝ) : ℝ :=
  exp (z ⬝ᵥ b) ^ 2 * (∑ k with (s k).age ≤ t, dL s Z w b k / S0 s Z w b k + q s Z w b t z ⬝ᵥ robust s Z w b cl *ᵥ q s Z w b t z)

/-- The variance of the page in its second form, `e^(2 β' z) {A + 2 q' C + q' Σ q}`, `A = ∑ a²` and `C = ∑ a D`. -/
theorem weights_two_forms (t : ℝ) (z : Fin p → ℝ) : variance s Z w b cl t z = exp (z ⬝ᵥ b) ^ 2 *
    (∑ c, aOf s Z w b cl c t ^ 2 + 2 * (q s Z w b t z ⬝ᵥ ∑ c, aOf s Z w b cl c t • dOf s Z w b cl c) +
      q s Z w b t z ⬝ᵥ robust s Z w b cl *ᵥ q s Z w b t z) := by
  have h1 : ∀ c, ∑ i with cl i = c, (a s Z w b i t + q s Z w b t z ⬝ᵥ dfbeta s Z w b i) =
      aOf s Z w b cl c t + q s Z w b t z ⬝ᵥ dOf s Z w b cl c := fun c => by
    rw [Finset.sum_add_distrib, aOf, dOf, dotProduct_sum]
  have h2 : q s Z w b t z ⬝ᵥ robust s Z w b cl *ᵥ q s Z w b t z = ∑ c, (q s Z w b t z ⬝ᵥ dOf s Z w b cl c) ^ 2 := by
    rw [robust, Matrix.sum_mulVec, dotProduct_sum]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [vecMulVec_mulVec, dotProduct_smul, dotProduct_comm (dOf s Z w b cl c)]
    simp [sq]
  rw [variance, h2, dotProduct_sum, Finset.mul_sum (a := (2 : ℝ)), ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  congr 1
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [h1, dotProduct_smul, smul_eq_mul]; ring

end forms

variable {s : κ → Share ι} {Z : ι → Fin p → ℝ} {w : ι → ℝ} {b : Fin p → ℝ}

/-! ## Theorem 2 -/

section scale
variable {kap : ℝ} (hk : 0 < kap)
include hk

omit [Fintype ι] [DecidableEq ι] [Fintype κ] hk in
lemma scale_S0 (k : κ) : S0 s Z (kap • w) b k = kap * S0 s Z w b k := by
  rw [S0, S0, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring

omit [Fintype ι] [DecidableEq ι] [Fintype κ] in
lemma scale_E (k : κ) (j : Fin p) : E s Z (kap • w) b k j = E s Z w b k j := by
  have : ∑ i ∈ (s k).R, (s k).f i * (kap • w) i * exp (Z i ⬝ᵥ b) * Z i j = kap * ∑ i ∈ (s k).R, (s k).f i * w i * exp (Z i ⬝ᵥ b) * Z i j := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
  rw [E, E, scale_S0, this, mul_div_mul_left _ _ hk.ne']

omit [Fintype ι] [DecidableEq ι] [Fintype κ] in
lemma scale_dL (k : κ) : dL s Z (kap • w) b k = dL s Z w b k := by
  have : ∑ i ∈ (s k).D, (kap • w) i = kap * ∑ i ∈ (s k).D, w i := by rw [Finset.mul_sum]; rfl
  rw [dL, dL, scale_S0, this, mul_left_comm, mul_div_mul_left _ _ hk.ne']

omit [Fintype ι] in
lemma scale_U (i : ι) : U s Z (kap • w) b i = U s Z w b i := by
  funext j; simp only [U, dM, scale_E hk, scale_dL hk]

omit [Fintype ι] [DecidableEq ι] in
lemma scale_info : info s Z (kap • w) b = kap • info s Z w b := by
  funext j j'
  simp only [info, Matrix.smul_apply, smul_eq_mul, Finset.mul_sum, scale_E hk, scale_S0]
  refine Finset.sum_congr rfl fun k _ => ?_
  have h1 : ∑ i ∈ (s k).R, (s k).f i * (kap • w) i * exp (Z i ⬝ᵥ b) * (Z i j * Z i j') =
      kap * ∑ i ∈ (s k).R, (s k).f i * w i * exp (Z i ⬝ᵥ b) * (Z i j * Z i j') := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
  have h2 : ∑ i ∈ (s k).D, (s k).u * (kap • w) i = kap * ∑ i ∈ (s k).D, (s k).u * w i := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
  rw [h1, h2, mul_div_mul_left _ _ hk.ne']; ring

omit [Fintype ι] in
lemma scale_dfbeta (hI : IsUnit (info s Z w b).det) (i : ι) : dfbeta s Z (kap • w) b i = dfbeta s Z w b i := by
  have hinv : (kap • info s Z w b)⁻¹ = kap⁻¹ • (info s Z w b)⁻¹ := by
    refine Matrix.inv_eq_left_inv ?_
    rw [Matrix.smul_mul, Matrix.mul_smul, nonsing_inv_mul _ hI, smul_smul, inv_mul_cancel₀ hk.ne', one_smul]
  rw [dfbeta, dfbeta, scale_U hk, scale_info hk, hinv, smul_mulVec, smul_smul, Pi.smul_apply, smul_eq_mul]
  congr 1; field_simp

omit [Fintype ι] in
lemma scale_a (i : ι) (t : ℝ) : a s Z (kap • w) b i t = a s Z w b i t := by
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [dM, dM, scale_dL hk, scale_S0, Pi.smul_apply, smul_eq_mul, mul_div_mul_left _ _ hk.ne']

omit [Fintype ι] [DecidableEq ι] in
lemma scale_q (t : ℝ) (z : Fin p → ℝ) : q s Z (kap • w) b t z = q s Z w b t z := by
  funext j; simp only [q, scale_E hk, scale_dL hk]

/-- **Theorem 2** of cox_weights.rst (scale), the first half: with all weights times one number the fitted coefficients are the same,
and so are the curve and its variance, by clusters too. -/
theorem weights_scale (hI : IsUnit (info s Z w b).det) (cl : ι → C) (t : ℝ) (z : Fin p → ℝ) :
    ((∀ j, score s Z (kap • w) b j = 0) ↔ ∀ j, score s Z w b j = 0) ∧ curve s Z (kap • w) b t z = curve s Z w b t z ∧
      variance s Z (kap • w) b cl t z = variance s Z w b cl t z := by
  refine ⟨forall_congr' fun j => ?_, ?_, ?_⟩
  · have : score s Z (kap • w) b j = kap * score s Z w b j := by
      rw [score, score, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by rw [scale_U hk, Pi.smul_apply, smul_eq_mul, mul_assoc]
    rw [this, mul_eq_zero, or_iff_right hk.ne']
  · simp only [curve, Lam, scale_dL hk]
  · simp only [variance, scale_a hk, scale_q hk, scale_dfbeta hk hI]

/-- **Theorem 2** of cox_weights.rst, the second half: the first part of the variance that it replaces is divided by the number, and
the second stays. -/
theorem weights_scale_replaced (hI : IsUnit (info s Z w b).det) (cl : ι → C) (t : ℝ) (z : Fin p → ℝ) :
    replaced s Z (kap • w) b cl t z = exp (z ⬝ᵥ b) ^ 2 * ((∑ k with (s k).age ≤ t, dL s Z w b k / S0 s Z w b k) / kap +
      q s Z w b t z ⬝ᵥ robust s Z w b cl *ᵥ q s Z w b t z) := by
  have h1 : robust s Z (kap • w) b cl = robust s Z w b cl := by simp only [robust, dOf, scale_dfbeta hk hI]
  rw [replaced, h1, scale_q hk, Finset.sum_div]
  congr 2
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [scale_dL hk, scale_S0, div_div, mul_comm kap]

/-- So that variance is another one with the weights times any number but 1, from the first failure on. -/
theorem weights_scale_changes (hw : ∀ i, 0 < w i) (hI : IsUnit (info s Z w b).det) (cl : ι → C) (h1 : kap ≠ 1) {t : ℝ}
    (ht : ∃ k, (s k).age ≤ t) (z : Fin p → ℝ) : replaced s Z (kap • w) b cl t z ≠ replaced s Z w b cl t z := by
  rw [weights_scale_replaced hk hI, replaced]
  obtain ⟨k0, hk0⟩ := ht
  have hG : 0 < ∑ k with (s k).age ≤ t, dL s Z w b k / S0 s Z w b k :=
    Finset.sum_pos (fun k _ => div_pos (div_pos (mul_pos (s k).u_pos (Finset.sum_pos (fun i _ => hw i) (s k).some))
      (S0_pos hw k)) (S0_pos hw k)) ⟨k0, by simpa using hk0⟩
  intro h
  have h2 := mul_left_cancel₀ (by positivity : exp (z ⬝ᵥ b) ^ 2 ≠ 0) h
  have h3 := add_right_cancel h2
  rw [div_eq_iff hk.ne'] at h3
  exact h1 (mul_left_cancel₀ hG.ne' (by rw [mul_one]; exact h3.symm))

end scale

/-! ## Theorem 4 -/

section last

/-- the page's `h = e_j / S_0`, the share of the risk -/
noncomputable def shareOf (s : κ → Share ι) (Z : ι → Fin p → ℝ) (w : ι → ℝ) (b : Fin p → ℝ) (k : κ) (i : ι) : ℝ :=
  w i * exp (Z i ⬝ᵥ b) / S0 s Z w b k

/-- the mean of the covariates over the others at risk, `E_-` -/
noncomputable def others (s : κ → Share ι) (Z : ι → Fin p → ℝ) (w : ι → ℝ) (b : Fin p → ℝ) (k : κ) (j : ι) (c : Fin p) : ℝ :=
  (∑ i ∈ (s k).R.erase j, w i * exp (Z i ⬝ᵥ b) * Z i c) / ∑ i ∈ (s k).R.erase j, w i * exp (Z i ⬝ᵥ b)

variable {k : κ} {j : ι} (hw : ∀ i, 0 < w i) (hD : (s k).D = {j}) (hu : (s k).u = 1) (hf : ∀ i, (s k).f i = 1)
include hw hD hu hf

omit [Fintype ι] [Fintype κ] in
lemma sole_dL : dL s Z w b k = w j / S0 s Z w b k := by rw [dL, hu, hD, Finset.sum_singleton, one_mul]

omit [Fintype ι] [Fintype κ] in
/-- The others' shares add up to `1 - h`. -/
lemma others_share : ∑ i ∈ (s k).R.erase j, shareOf s Z w b k i = 1 - shareOf s Z w b k j := by
  have hj : j ∈ (s k).R := (s k).sub (by rw [hD]; simp)
  have h0 := (S0_pos (s := s) (Z := Z) (b := b) hw k).ne'
  have h1 : ∑ i ∈ (s k).R, shareOf s Z w b k i = 1 := by
    simp only [shareOf]
    rw [← Finset.sum_div, div_eq_one_iff_eq h0]
    exact Finset.sum_congr rfl fun i _ => by rw [hf, one_mul]
  rw [← h1, ← Finset.add_sum_erase _ _ hj]; ring

omit [Fintype ι] [Fintype κ] in
/-- **Theorem 4 (a)** of cox_weights.rst: unit `j` alone fails, with the share `h` of the risk. What the time adds to `a_j` is
`(1 - h) w_j / S_0`, and to the `a_i` of another unit at risk `-(e_i / S_0) w_j / S_0`; for `h = 1` it adds nothing to any unit. -/
theorem weights_last_influence :
    w j / S0 s Z w b k * dM s Z w b k j = (1 - shareOf s Z w b k j) * (w j / S0 s Z w b k) ∧
    (∀ i ∈ (s k).R, i ≠ j → w i / S0 s Z w b k * dM s Z w b k i = -shareOf s Z w b k i * (w j / S0 s Z w b k)) ∧
    (shareOf s Z w b k j = 1 → ∀ i, w i / S0 s Z w b k * dM s Z w b k i = 0) := by
  have hj : j ∈ (s k).R := (s k).sub (by rw [hD]; simp)
  have h0 := (S0_pos (s := s) (Z := Z) (b := b) hw k).ne'
  have h1 : w j / S0 s Z w b k * dM s Z w b k j = (1 - shareOf s Z w b k j) * (w j / S0 s Z w b k) := by
    rw [dM, sole_dL hw hD hu hf, hu, hf, hD]
    simp only [Finset.mem_singleton, ite_true, hj, one_mul, shareOf]; field_simp
  have h2 : ∀ i ∈ (s k).R, i ≠ j → w i / S0 s Z w b k * dM s Z w b k i = -shareOf s Z w b k i * (w j / S0 s Z w b k) := fun i hi hij => by
    rw [dM, sole_dL hw hD hu hf, hu, hf, hD]
    simp only [Finset.mem_singleton, hij, ite_false, hi, ite_true, one_mul, shareOf]; field_simp; ring
  refine ⟨h1, h2, fun h i => ?_⟩
  by_cases hij : i = j
  · rw [hij, h1, h]; ring
  · by_cases hi : i ∈ (s k).R
    · -- there is no other unit at risk
      have h3 := others_share (Z := Z) (b := b) hw hD hu hf
      rw [h, sub_self] at h3
      have h4 : 0 < ∑ i ∈ (s k).R.erase j, shareOf s Z w b k i :=
        Finset.sum_pos (fun i _ => div_pos (mul_pos (hw i) (exp_pos _)) (S0_pos hw k)) ⟨i, Finset.mem_erase.mpr ⟨hij, hi⟩⟩
      exact absurd h3 h4.ne'
    · rw [dM, hD]; simp [hij, hi]

omit [Fintype ι] [Fintype κ] in
/-- **Theorem 4 (b)** of cox_weights.rst: `Z_j - E = (1 - h) (Z_j - E_-)`; the time adds `w_j (Z_j - E) (1 - h)` to the weighted score of `j`
and `-e_i (Z_i - E) w_j / S_0` to those of the others, whose shares add up to `1 - h`. -/
theorem weights_last_scores (c : Fin p) :
    Z j c - E s Z w b k c = (1 - shareOf s Z w b k j) * (Z j c - others s Z w b k j c) ∧
    w j * ((Z j c - E s Z w b k c) * dM s Z w b k j) = w j * (Z j c - E s Z w b k c) * (1 - shareOf s Z w b k j) ∧
    (∀ i ∈ (s k).R, i ≠ j → w i * ((Z i c - E s Z w b k c) * dM s Z w b k i) =
      -(w i * exp (Z i ⬝ᵥ b)) * (Z i c - E s Z w b k c) * (w j / S0 s Z w b k)) ∧
    ∑ i ∈ (s k).R.erase j, shareOf s Z w b k i = 1 - shareOf s Z w b k j := by
  have hj : j ∈ (s k).R := (s k).sub (by rw [hD]; simp)
  have hS := S0_pos (s := s) (Z := Z) (b := b) hw k
  refine ⟨?_, ?_, fun i hi hij => ?_, others_share hw hD hu hf⟩
  · have h1 : E s Z w b k c * S0 s Z w b k = w j * exp (Z j ⬝ᵥ b) * Z j c + ∑ i ∈ (s k).R.erase j, w i * exp (Z i ⬝ᵥ b) * Z i c := by
      rw [E, div_mul_cancel₀ _ hS.ne', Finset.add_sum_erase _ (fun i => w i * exp (Z i ⬝ᵥ b) * Z i c) hj]
      exact Finset.sum_congr rfl fun i _ => by rw [hf, one_mul]
    have h2 : S0 s Z w b k = w j * exp (Z j ⬝ᵥ b) + ∑ i ∈ (s k).R.erase j, w i * exp (Z i ⬝ᵥ b) := by
      rw [S0, Finset.add_sum_erase _ (fun i => w i * exp (Z i ⬝ᵥ b)) hj]
      exact Finset.sum_congr rfl fun i _ => by rw [hf, one_mul]
    rcases (s k).R.erase j |>.eq_empty_or_nonempty with he | he
    · rw [he, Finset.sum_empty, add_zero] at h1 h2
      have h3 : shareOf s Z w b k j = 1 := by rw [shareOf, ← h2, div_self hS.ne']
      have h4 : E s Z w b k c = Z j c := by
        rw [← h2, mul_comm (S0 s Z w b k)] at h1; exact mul_right_cancel₀ hS.ne' h1
      rw [h3, h4]; ring
    · have h5 : 0 < ∑ i ∈ (s k).R.erase j, w i * exp (Z i ⬝ᵥ b) := Finset.sum_pos (fun i _ => mul_pos (hw i) (exp_pos _)) he
      rw [others, shareOf]
      have h6 : E s Z w b k c = (w j * exp (Z j ⬝ᵥ b) * Z j c + ∑ i ∈ (s k).R.erase j, w i * exp (Z i ⬝ᵥ b) * Z i c) / S0 s Z w b k := by
        rw [eq_div_iff hS.ne']; exact h1
      rw [h6]
      field_simp
      rw [h2]; ring
  · rw [dM, sole_dL hw hD hu hf, hu, hf, hD]
    simp only [Finset.mem_singleton, ite_true, hj, one_mul, shareOf]; ring
  · rw [dM, sole_dL hw hD hu hf, hu, hf, hD]
    simp only [Finset.mem_singleton, hij, ite_false, hi, ite_true, one_mul]; ring

omit [Fintype ι] [Fintype κ] in
/-- **Theorem 4 (b)** of cox_weights.rst, "no more than a multiple of `1 - h`": where the covariate of no two units at risk differs by more
than `r`, the time adds at most `2 r w_j (1 - h)` to all the weighted scores together, each in size. -/
theorem weights_last_small {c : Fin p} {r : ℝ} (hr : ∀ i ∈ (s k).R, ∀ l ∈ (s k).R, |Z i c - Z l c| ≤ r) :
    ∑ i ∈ (s k).R, |w i * ((Z i c - E s Z w b k c) * dM s Z w b k i)| ≤ 2 * r * w j * (1 - shareOf s Z w b k j) := by
  have hj : j ∈ (s k).R := (s k).sub (by rw [hD]; simp)
  have hS := S0_pos (s := s) (Z := Z) (b := b) hw k
  obtain ⟨-, h2, h3, h4⟩ := weights_last_scores (Z := Z) (b := b) hw hD hu hf c
  have hsh : 0 ≤ 1 - shareOf s Z w b k j := by
    rw [← h4]; exact Finset.sum_nonneg fun i _ => (div_pos (mul_pos (hw i) (exp_pos _)) hS).le
  have h5 : ∀ i ∈ (s k).R, |Z i c - E s Z w b k c| ≤ r := fun i hi => by
    have hm : ∀ x, mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) (fun _ => x) = x := mean_const (R_some k) (part_pos hw k) _
    rw [E_mean, abs_le]
    constructor
    · have := mean_mono (R_some k) (part_pos hw k) (fun i => Z i ⬝ᵥ b) (g := fun l => Z l c) (h := fun _ => Z i c + r)
        fun l hl => by linarith [(abs_le.mp (hr i hi l hl)).1]
      rw [hm] at this; linarith
    · have := mean_mono (R_some k) (part_pos hw k) (fun i => Z i ⬝ᵥ b) (h := fun l => Z l c) (g := fun _ => Z i c - r)
        fun l hl => by linarith [(abs_le.mp (hr i hi l hl)).2]
      rw [hm] at this; linarith
  rw [← Finset.add_sum_erase _ _ hj, h2]
  have h6 : |w j * (Z j c - E s Z w b k c) * (1 - shareOf s Z w b k j)| ≤ r * w j * (1 - shareOf s Z w b k j) := by
    rw [abs_mul, abs_mul, abs_of_pos (hw j), abs_of_nonneg hsh]
    have := mul_le_mul_of_nonneg_left (h5 j hj) (hw j).le
    exact mul_le_mul_of_nonneg_right (by linarith) hsh
  have h7 : ∑ i ∈ (s k).R.erase j, |w i * ((Z i c - E s Z w b k c) * dM s Z w b k i)| ≤ r * w j * (1 - shareOf s Z w b k j) := by
    rw [← h4, Finset.mul_sum]
    refine Finset.sum_le_sum fun i hi => ?_
    obtain ⟨hij, hi'⟩ := Finset.mem_erase.mp hi
    rw [h3 i hi' hij, abs_mul, abs_mul, abs_neg, abs_of_pos (mul_pos (hw i) (exp_pos _)), abs_of_pos (div_pos (hw j) hS), shareOf]
    calc _ ≤ w i * exp (Z i ⬝ᵥ b) * r * (w j / S0 s Z w b k) := by
          have := hw i; have := hw j; gcongr; exact h5 i hi'
      _ = _ := by ring
  linarith

end last

/-! ## Theorem 5 -/

section onePass
variable (s Z w b)

/-- `Γ_s(t)`, the sum of `dΛ / S_0` from the event time `x` to `t`, both with it -/
noncomputable def gam (x t : ℝ) : ℝ := ∑ k with x ≤ (s k).age ∧ (s k).age ≤ t, dL s Z w b k / S0 s Z w b k

/-- what `a_i` was before `x` -/
noncomputable def aBefore (i : ι) (x : ℝ) : ℝ := ∑ k with (s k).age < x, w i / S0 s Z w b k * dM s Z w b k i

variable {s Z w b}

omit [Fintype ι] in
lemma a_split (i : ι) {x t : ℝ} (hxt : x ≤ t) : a s Z w b i t = aBefore s Z w b i x +
    ∑ k with x ≤ (s k).age ∧ (s k).age ≤ t, w i / S0 s Z w b k * dM s Z w b k i := by
  classical
  rw [a, aBefore, ← Finset.sum_union]
  · refine Finset.sum_congr (Finset.ext fun k => ?_) fun _ _ => rfl
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_union]
    constructor
    · intro h; rcases lt_or_ge (s k).age x with h1 | h1
      · exact Or.inl h1
      · exact Or.inr ⟨h1, h⟩
    · rintro (h | h)
      · exact h.le.trans hxt
      · exact h.2
  · refine Finset.disjoint_filter.mpr fun k _ h1 h2 => absurd h2.1 (not_le.mpr h1)

omit [Fintype ι] in
/-- **Theorem 5** of cox_weights.rst, one unit: while it is at risk and has not failed, `a_i(t) = K - e_i Γ_x(t)`, from any event time `x` of its
own on, with `K` what `a_i` was before `x`. -/
theorem weights_line (i : ι) {x t : ℝ} (hxt : x ≤ t)
    (h : ∀ k, x ≤ (s k).age → (s k).age ≤ t → i ∈ (s k).R ∧ i ∉ (s k).D ∧ (s k).f i = 1) :
    a s Z w b i t = aBefore s Z w b i x - w i * exp (Z i ⬝ᵥ b) * gam s Z w b x t := by
  rw [a_split i hxt, gam, Finset.mul_sum, sub_eq_add_neg, ← Finset.sum_neg_distrib]
  congr 1
  refine Finset.sum_congr rfl fun k hk => ?_
  obtain ⟨h1, h2⟩ := (Finset.mem_filter.mp hk).2
  obtain ⟨h3, h4, h5⟩ := h k h1 h2
  rw [dM]; simp only [h3, h4, h5, ite_true, ite_false]; ring

omit [Fintype ι] in
/-- **Theorem 5** of cox_weights.rst: after it has left, and before it enters, `a_i` is constant. -/
theorem weights_left (i : ι) {x t : ℝ} (hxt : x ≤ t) (h : ∀ k, x ≤ (s k).age → (s k).age ≤ t → i ∉ (s k).R) :
    a s Z w b i t = aBefore s Z w b i x := by
  rw [a_split i hxt, Finset.sum_eq_zero, add_zero]
  intro k hk
  obtain ⟨h1, h2⟩ := (Finset.mem_filter.mp hk).2
  have h3 := h k h1 h2
  have h4 : i ∉ (s k).D := fun h4 => h3 ((s k).sub h4)
  rw [dM]; simp [h3, h4]

omit [Fintype ι] in
/-- "For a unit at risk both `K ≤ 0` and `-e_i Γ_x ≤ 0`, so that nothing cancels." -/
theorem weights_no_cancel (hw : ∀ i, 0 < w i) (i : ι) (x t : ℝ) (h : ∀ k, (s k).age < x → i ∉ (s k).D) :
    aBefore s Z w b i x ≤ 0 ∧ -(w i * exp (Z i ⬝ᵥ b) * gam s Z w b x t) ≤ 0 := by
  have hL : ∀ k, 0 < dL s Z w b k := fun k =>
    div_pos (mul_pos (s k).u_pos (Finset.sum_pos (fun i _ => hw i) (s k).some)) (S0_pos hw k)
  constructor
  · refine Finset.sum_nonpos fun k hk => ?_
    have h1 := h k (Finset.mem_filter.mp hk).2
    rw [dM, ite_eq_right h1]
    refine mul_nonpos_of_nonneg_of_nonpos (div_pos (hw i) (S0_pos hw k)).le ?_
    split_ifs with h2
    · have := (s k).f_pos i h2; have := hL k; rw [zero_sub, neg_nonpos]; positivity
    · simp
  · rw [neg_nonpos]
    refine mul_nonneg (mul_pos (hw i) (exp_pos _)).le (Finset.sum_nonneg fun k _ => (div_pos (hL k) (S0_pos hw k)).le)

variable (cl : ι → C)

/-- the `K` of a cluster -/
noncomputable def clusterK (s : κ → Share ι) (Z : ι → Fin p → ℝ) (w : ι → ℝ) (b : Fin p → ℝ) (cl : ι → C) (c : C) (x : ℝ) : ℝ :=
  ∑ i with cl i = c, aBefore s Z w b i x

/-- the `R` of a cluster: the `e_i` of those of its rows that are at risk, `on` -/
noncomputable def clusterR (Z : ι → Fin p → ℝ) (w : ι → ℝ) (b : Fin p → ℝ) (cl : ι → C) (on : Finset ι) (c : C) : ℝ :=
  ∑ i with cl i = c, if i ∈ on then w i * exp (Z i ⬝ᵥ b) else 0

/-- From `x` to `t` no row of the cluster enters, leaves or fails: those `on` are at risk at every event time, the others at none. -/
def Steady (s : κ → Share ι) (cl : ι → C) (on : Finset ι) (c : C) (x t : ℝ) : Prop :=
  x ≤ t ∧ ∀ i, cl i = c → ∀ k, x ≤ (s k).age → (s k).age ≤ t →
    (i ∈ on → i ∈ (s k).R ∧ i ∉ (s k).D ∧ (s k).f i = 1) ∧ (i ∉ on → i ∉ (s k).R)

omit [Fintype C] in
/-- **Theorem 5** of cox_weights.rst, a cluster: between the times at which one of its rows enters or leaves it is a line `K - R Γ_x`. -/
theorem weights_cluster_line {on : Finset ι} {c : C} {x t : ℝ} (h : Steady s cl on c x t) :
    aOf s Z w b cl c t = clusterK s Z w b cl c x - clusterR Z w b cl on c * gam s Z w b x t := by
  rw [aOf, clusterK, clusterR, Finset.sum_mul, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i hi => ?_
  have hc := (Finset.mem_filter.mp hi).2
  by_cases hon : i ∈ on
  · rw [ite_eq_left hon]; exact weights_line i h.1 fun k h1 h2 => (h.2 i hc k h1 h2).1 hon
  · rw [ite_eq_right hon, zero_mul, sub_zero]; exact weights_left i h.1 fun k h1 h2 => (h.2 i hc k h1 h2).2 hon

/-- **Theorem 5** of cox_weights.rst: so `A(t)` and `C(t)` are had from sums of `K²`, `K R`, `R²`, `K D` and `R D`. The stretches that hold
`t` are put into pieces, `piece c` for that of the cluster `c`, each with an event time `x` from which its `Γ` is counted. -/
theorem weights_one_pass {Q : Type*} [Fintype Q] [DecidableEq Q] (piece : C → Q) (x : Q → ℝ) (on : C → Finset ι) (t : ℝ)
    (h : ∀ c, Steady s cl (on c) c (x (piece c)) t) (D : C → Fin p → ℝ) :
    let K := fun c => clusterK s Z w b cl c (x (piece c))
    let R := fun c => clusterR Z w b cl (on c) c
    let G := fun e => gam s Z w b (x e) t
    ∑ c, aOf s Z w b cl c t ^ 2 = ∑ e, ((∑ c with piece c = e, K c ^ 2) - 2 * G e * (∑ c with piece c = e, K c * R c) +
      G e ^ 2 * ∑ c with piece c = e, R c ^ 2) ∧
    ∑ c, aOf s Z w b cl c t • D c = ∑ e, ((∑ c with piece c = e, K c • D c) - G e • ∑ c with piece c = e, R c • D c) := by
  intro K R G
  have h1 : ∀ c, aOf s Z w b cl c t = K c - R c * G (piece c) := fun c => weights_cluster_line cl (h c)
  constructor
  · rw [← Finset.sum_fiberwise Finset.univ piece]
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun c hc => ?_
    rw [h1, (Finset.mem_filter.mp hc).2]; ring
  · rw [← Finset.sum_fiberwise Finset.univ piece]
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [Finset.smul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun c hc => ?_
    rw [h1, (Finset.mem_filter.mp hc).2, sub_smul, smul_smul, mul_comm]

end onePass

/-! ## For rows -/

section rows
variable {σ : Type*} {r : Rows ι σ p}

/-- What Theorem 5 asks holds of a row of one stratum while it is watched: from an event time `x` after its start, up to a `t` before its age. -/
theorem weights_row_at_risk {i : ι} {x t : ℝ} (hone : ∀ i l, r.stratum i = r.stratum l) (h1 : r.start i < x) (h2 : t < r.age i) :
    (∀ g, x ≤ (breslowShare r g).age → (breslowShare r g).age ≤ t →
      i ∈ (breslowShare r g).R ∧ i ∉ (breslowShare r g).D ∧ (breslowShare r g).f i = 1) ∧
    ∀ g, x ≤ (efronShare r g).age → (efronShare r g).age ≤ t →
      i ∈ (efronShare r g).R ∧ i ∉ (efronShare r g).D ∧ (efronShare r g).f i = 1 := by
  have h3 : ∀ g : r.events, x ≤ g.1.2 → g.1.2 ≤ t → i ∈ (r.event g).R ∧ i ∉ (r.event g).D := fun g h4 h5 => by
    obtain ⟨j, hj⟩ := (r.event g).some
    refine ⟨Rows.mem_R.mpr ⟨(hone i j).trans (Rows.mem_D.mp hj).1, h1.trans_le h4, h5.trans h2.le⟩, fun h => ?_⟩
    exact absurd (Rows.mem_D.mp h).2.2 (ne_of_gt (h5.trans_lt h2))
  refine ⟨fun g h4 h5 => ⟨(h3 g h4 h5).1, (h3 g h4 h5).2, rfl⟩, fun g h4 h5 => ⟨(h3 g.1 h4 h5).1, (h3 g.1 h4 h5).2, ?_⟩⟩
  exact ite_eq_right (h3 g.1 h4 h5).2

end rows

end Surpyval.CoxWeightsCurve

#print axioms Surpyval.CoxWeightsCurve.weights_two_forms
#print axioms Surpyval.CoxWeightsCurve.weights_scale
#print axioms Surpyval.CoxWeightsCurve.weights_scale_replaced
#print axioms Surpyval.CoxWeightsCurve.weights_scale_changes
#print axioms Surpyval.CoxWeightsCurve.weights_last_influence
#print axioms Surpyval.CoxWeightsCurve.weights_last_scores
#print axioms Surpyval.CoxWeightsCurve.weights_last_small
#print axioms Surpyval.CoxWeightsCurve.weights_line
#print axioms Surpyval.CoxWeightsCurve.weights_left
#print axioms Surpyval.CoxWeightsCurve.weights_no_cancel
#print axioms Surpyval.CoxWeightsCurve.weights_cluster_line
#print axioms Surpyval.CoxWeightsCurve.weights_one_pass
#print axioms Surpyval.CoxWeightsCurve.weights_row_at_risk
