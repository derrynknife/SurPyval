import SurpyvalProofs.FrailtyLaplace

/-!
# Shared frailty: the Laplace criterion has a highest point

Theorem 13 of `docs/proofs/frailty.rst`.
-/

open Real Set Filter Topology Matrix
open Surpyval.FrailtyCox Surpyval.FrailtyCoxFit Surpyval.FrailtyLaplace

namespace Surpyval.FrailtyLaplaceBest

set_option linter.unusedSectionVars false

variable {υ τ γ χ : Type*} [DecidableEq υ] [Fintype τ] [Fintype γ] [DecidableEq γ] [Fintype χ] (d : Cox υ τ γ χ)

/-! ## The matrix -/

lemma info_symm (β : χ → ℝ) (b : γ → ℝ) : (info d β b).IsHermitian := by
  refine Matrix.IsHermitian.ext fun g h => ?_
  rw [star_trivial]
  unfold info
  simp only [Matrix.of_apply]
  refine Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun j _ => ?_
  rcases eq_or_ne g h with rfl | hne
  · rfl
  · rw [ite_eq_right hne, ite_eq_right hne.symm]; ring

lemma info_quad (β : χ → ℝ) (b v : γ → ℝ) : v ⬝ᵥ (info d β b *ᵥ v) = ∑ t, ∑ j ∈ Finset.range (d.failed t).card,
    (∑ g, part d (d.pred β b) t j g * v g ^ 2 - (∑ g, part d (d.pred β b) t j g * v g) ^ 2) := by
  unfold info Matrix.mulVec dotProduct
  simp only [Matrix.of_apply, Finset.sum_mul, Finset.mul_sum]
  calc _ = ∑ t, ∑ j ∈ Finset.range (d.failed t).card, ∑ g, ∑ h, v g * (((if g = h then part d (d.pred β b) t j g else 0) -
        part d (d.pred β b) t j g * part d (d.pred β b) t j h) * v h) := by
        rw [Finset.sum_congr rfl fun g _ => Finset.sum_comm, Finset.sum_comm]
        refine Finset.sum_congr rfl fun t _ => ?_
        rw [Finset.sum_congr rfl fun g _ => Finset.sum_comm, Finset.sum_comm]
    _ = _ := by
        refine Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun j _ => ?_
        rw [sq (∑ g, _), Finset.sum_mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun g _ => ?_
        simp only [sub_mul, mul_sub, Finset.sum_sub_distrib, ite_mul, zero_mul, mul_ite, mul_zero, Finset.sum_ite_eq,
          Finset.mem_univ, ite_true]
        congr 1
        · ring
        · exact Finset.sum_congr rfl fun h _ => by ring

lemma info_nonneg (β : χ → ℝ) (b v : γ → ℝ) : 0 ≤ v ⬝ᵥ (info d β b *ᵥ v) := by
  rw [info_quad]
  refine Finset.sum_nonneg fun t _ => Finset.sum_nonneg fun j hj => ?_
  have hj := Finset.mem_range.mp hj
  obtain ⟨m, hm⟩ : ∃ m, m = ∑ g, part d (d.pred β b) t j g * v g := ⟨_, rfl⟩
  have h : 0 ≤ ∑ g, part d (d.pred β b) t j g * (v g - m) ^ 2 :=
    Finset.sum_nonneg fun g _ => mul_nonneg (part_nonneg hj g) (sq_nonneg _)
  have e : ∑ g, part d (d.pred β b) t j g * (v g - m) ^ 2 =
      ∑ g, part d (d.pred β b) t j g * v g ^ 2 - 2 * m * (∑ g, part d (d.pred β b) t j g * v g) +
        m ^ 2 * ∑ g, part d (d.pred β b) t j g := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun g _ => by ring
  rw [e, part_sum hj, ← hm] at h
  rw [← hm]; linarith

/-- `det (1 + X) ≥ 1 + tr X` for a matrix without a negative direction. -/
lemma one_add_trace_le {X : Matrix γ γ ℝ} (hX : X.IsHermitian) (h0 : ∀ v, 0 ≤ v ⬝ᵥ (X *ᵥ v)) :
    1 + X.trace ≤ det (1 + X) := by
  have hA : (1 + X).IsHermitian := Matrix.isHermitian_one.add hX
  have ge (i : γ) : 1 ≤ hA.eigenvalues i := by
    obtain ⟨u, hu⟩ : ∃ u : γ → ℝ, u = (hA.eigenvectorBasis i).ofLp := ⟨_, rfl⟩
    have h1 : (1 + X) *ᵥ u = hA.eigenvalues i • u := by rw [hu]; exact hA.mulVec_eigenvectorBasis i
    have h2 : u ⬝ᵥ u = 1 := by
      have h := hA.eigenvectorBasis.orthonormal.1 i
      have h' : ‖hA.eigenvectorBasis i‖ ^ 2 = 1 := by rw [h]; norm_num
      rw [EuclideanSpace.real_norm_sq_eq] at h'
      rw [hu, ← h']; unfold dotProduct
      exact Finset.sum_congr rfl fun k _ => (sq _).symm
    have h3 := congrArg (fun w => u ⬝ᵥ w) h1
    simp only [Matrix.add_mulVec, Matrix.one_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul, h2, mul_one] at h3
    linarith [h0 u]
  have t1 : 1 + X.trace = 1 + ∑ i, (hA.eigenvalues i - 1) := by
    have h := hA.trace_eq_sum_eigenvalues
    rw [Matrix.trace_add, Matrix.trace_one] at h
    simp only [RCLike.ofReal_real_eq_id, id_eq] at h
    rw [Finset.sum_sub_distrib, ← h]; simp
  have t2 : det (1 + X) = ∏ i, hA.eigenvalues i := by
    rw [hA.det_eq_prod_eigenvalues]; simp
  rw [t1, t2]
  have key : ∀ r : Finset γ, 0 ≤ ∑ i ∈ r, (hA.eigenvalues i - 1) ∧
      1 + ∑ i ∈ r, (hA.eigenvalues i - 1) ≤ ∏ i ∈ r, hA.eigenvalues i := by
    intro r
    induction r using Finset.induction_on with
    | empty => simp
    | insert a r ha ih =>
      rw [Finset.sum_insert ha, Finset.prod_insert ha]
      have := ge a
      constructor
      · linarith [ih.1]
      · nlinarith [mul_le_mul_of_nonneg_left ih.2 (by linarith : 0 ≤ hA.eigenvalues a), mul_nonneg (sub_nonneg.mpr this) ih.1]
  exact (key _).2

/-- The determinant of the criterion. -/
noncomputable def detAt (s : ℝ) (β : χ → ℝ) (b : γ → ℝ) : ℝ := det (1 + s ^ 2 • info d β b)

lemma detAt_ge (s : ℝ) (β : χ → ℝ) (b : γ → ℝ) : 1 + s ^ 2 * (info d β b).trace ≤ detAt d s β b := by
  have h := one_add_trace_le (X := s ^ 2 • info d β b)
    (by
      refine Matrix.IsHermitian.ext fun g h => ?_
      have := (info_symm d β b).apply g h
      simp only [Matrix.smul_apply, star_trivial, smul_eq_mul] at this ⊢
      rw [this])
    fun v => by
      rw [Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
      exact mul_nonneg (sq_nonneg s) (info_nonneg d β b v)
  rwa [Matrix.trace_smul, smul_eq_mul] at h

lemma trace_eq (β : χ → ℝ) (b : γ → ℝ) : (info d β b).trace = ∑ t, ∑ j ∈ Finset.range (d.failed t).card,
    ∑ g, part d (d.pred β b) t j g * (1 - part d (d.pred β b) t j g) := by
  unfold info Matrix.trace
  simp only [Matrix.diag_apply, Matrix.of_apply, ite_true]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun g _ => by ring

variable {d} in
lemma part_le_one {x : υ → ℝ} {t : τ} {j : ℕ} (hj : j < (d.failed t).card) (g : γ) : part d x t j g ≤ 1 := by
  rw [← part_sum (d := d) (x := x) hj]
  exact Finset.single_le_sum (fun g _ => part_nonneg hj g) (Finset.mem_univ g)

/-- One group's part of the trace is at most all of it. -/
lemma part_le_trace (β : χ → ℝ) (b : γ → ℝ) (t : τ) {j : ℕ} (hj : j < (d.failed t).card) (g : γ) :
    part d (d.pred β b) t j g * (1 - part d (d.pred β b) t j g) ≤ (info d β b).trace := by
  have n (t : τ) (j) (hj : j < (d.failed t).card) (g : γ) :
      0 ≤ part d (d.pred β b) t j g * (1 - part d (d.pred β b) t j g) :=
    mul_nonneg (part_nonneg hj g) (by linarith [part_le_one (d := d) (x := d.pred β b) hj g])
  rw [trace_eq]
  calc _ ≤ ∑ g, part d (d.pred β b) t j g * (1 - part d (d.pred β b) t j g) :=
        Finset.single_le_sum (f := fun g => part d (d.pred β b) t j g * (1 - part d (d.pred β b) t j g))
          (fun g _ => n t j hj g) (Finset.mem_univ g)
    _ ≤ ∑ j ∈ Finset.range (d.failed t).card, ∑ g, part d (d.pred β b) t j g * (1 - part d (d.pred β b) t j g) :=
        Finset.single_le_sum (f := fun j => ∑ g, part d (d.pred β b) t j g * (1 - part d (d.pred β b) t j g))
          (fun j hj => Finset.sum_nonneg fun g _ => n t j (Finset.mem_range.mp hj) g) (Finset.mem_range.mpr hj)
    _ ≤ _ := Finset.single_le_sum (f := fun t => ∑ j ∈ Finset.range (d.failed t).card,
          ∑ g, part d (d.pred β b) t j g * (1 - part d (d.pred β b) t j g))
          (fun t _ => Finset.sum_nonneg fun j hj => Finset.sum_nonneg fun g _ => n t j (Finset.mem_range.mp hj) g)
          (Finset.mem_univ t)

/-! ## The shares -/

/-- A unit at risk whose predictor is no more than `L` below any other's has a share that is at least a number. -/
lemma part_ge {x : υ → ℝ} {t : τ} {j : ℕ} (hj : j < (d.failed t).card) {k : υ} (hk : k ∈ d.risk t) {L : ℝ}
    (h : ∀ i ∈ d.risk t, x i ≤ x k + L) :
    1 / ((d.failed t).card * ((d.risk t).card * exp L)) ≤ part d x t j (d.group k) := by
  have hc : (0 : ℝ) < (d.failed t).card := by exact_mod_cast card_pos d t
  have hr : (0 : ℝ) < (d.risk t).card := by exact_mod_cast (risk_nonempty d t).card_pos
  have n1 : 1 / (d.failed t).card * exp (x k) ≤ num d x t j (d.group k) :=
    (mul_le_mul_of_nonneg_right (weight_ge d t hj k) (exp_pos _).le).trans
      (Finset.single_le_sum (f := fun i => d.weight t j i * exp (x i))
        (fun i _ => mul_nonneg (weight_pos d t hj i).le (exp_pos _).le) (Finset.mem_filter.mpr ⟨hk, rfl⟩))
  have n2 : d.denom x t j ≤ (d.risk t).card * exp L * exp (x k) := by
    unfold Cox.denom
    have : ∀ i ∈ d.risk t, d.weight t j i * exp (x i) ≤ exp L * exp (x k) := by
      intro i hi
      have w1 : d.weight t j i ≤ 1 := by
        unfold Cox.weight; split_ifs <;> linarith [(left_bounds d t hj).1]
      calc _ ≤ 1 * exp (x i) := mul_le_mul_of_nonneg_right w1 (exp_pos _).le
        _ ≤ _ := by rw [one_mul, ← exp_add]; exact exp_le_exp.mpr (by linarith [h i hi])
    have := Finset.sum_le_card_nsmul _ _ _ this
    rw [nsmul_eq_mul] at this; linarith
  unfold part
  rw [le_div_iff₀ (denom_pos d x t hj)]
  refine le_trans ?_ n1
  calc _ ≤ 1 / ((d.failed t).card * ((d.risk t).card * exp L)) * ((d.risk t).card * exp L * exp (x k)) := by gcongr
    _ = _ := by field_simp

/-- At the best point the effects are `s²` times the slopes. -/
lemma best_slope {s : ℝ} {β : χ → ℝ} {c : γ → ℝ} (h : ∀ β' c', scaled d s β' c' ≤ scaled d s β c) (g : γ) :
    c g = s * slope d β (s • c) g := by
  have h1 : HasDerivAt (fun u : ℝ => scaled d s β (c + u • Pi.single g 1)) (s * slope d β (s • c) g - c g) 0 := by
    have a1 := PL_along d β (s • c) (s • Pi.single g 1) 0
    have a2 : HasDerivAt (fun u : ℝ => (c + u • Pi.single g 1) ⬝ᵥ (c + u • (Pi.single g 1 : γ → ℝ)) / 2) (c g) 0 := by
      have e : (fun u : ℝ => (c + u • Pi.single g 1) ⬝ᵥ (c + u • (Pi.single g 1 : γ → ℝ)) / 2) =
          fun u => (c ⬝ᵥ c) / 2 + u * c g + u ^ 2 / 2 := by
        ext u
        simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul,
          dotProduct_single, single_dotProduct, Pi.single_eq_same, mul_one, one_mul, Pi.add_apply, Pi.smul_apply]
        ring
      rw [e]
      have := (((hasDerivAt_id' (0 : ℝ)).mul_const (c g)).const_add ((c ⬝ᵥ c) / 2)).fun_add
        ((hasDerivAt_pow 2 (0 : ℝ)).div_const 2)
      exact this.congr_deriv (by simp)
    unfold scaled
    have e (u : ℝ) : s • (c + u • Pi.single g 1) = s • c + u • s • (Pi.single g 1 : γ → ℝ) := by
      rw [smul_add, smul_comm s u]
    simp only [e]
    refine (a1.fun_sub a2).congr_deriv ?_
    rw [zero_smul, add_zero]
    congr 1
    rw [Finset.sum_eq_single g (fun k _ hk => by simp [Pi.single_eq_of_ne hk]) (by simp)]
    simp [mul_comm]
  have h2 : IsLocalMax (fun u : ℝ => scaled d s β (c + u • Pi.single g 1)) 0 :=
    Eventually.of_forall fun u => by simpa using h β (c + u • Pi.single g 1)
  linarith [h2.hasDerivAt_eq_zero h1]

/-! ## The criterion falls at a variance without end -/

/-- Where the criterion is at least `-M`, at a best point, `s` is bounded. -/
lemma s_bounded (hn : ∀ v, ¬ d.Separates v) (ha : d.NoAlias)
    (hm : ∃ t, ∃ f ∈ d.failed t, ∃ k ∈ d.risk t, d.group k ≠ d.group f) (M : ℝ) :
    ∃ S, ∀ s, 0 ≤ s → ∀ β c, (∀ β' c', scaled d s β' c' ≤ scaled d s β c) →
      -M ≤ scaled d s β c - 1 / 2 * log (detAt d s β (s • c)) → s ≤ S := by
  classical
  obtain ⟨t₀, f₀, hf₀, k₀, hk₀, hne⟩ := hm
  have : Nonempty τ := ⟨t₀⟩
  -- the least share of a failure's group
  obtain ⟨L, hL⟩ : ∃ L : τ → ℝ, L = fun t => M + (d.failed t).card * log (d.failed t).card := ⟨_, rfl⟩
  obtain ⟨t₁, ht₁⟩ := Finite.exists_min fun t => 1 / ((d.failed t).card * ((d.risk t).card * exp (L t)))
  obtain ⟨c₀, hc₀⟩ : ∃ c₀, c₀ = 1 / ((d.failed t₁).card * ((d.risk t₁).card * exp (L t₁))) := ⟨_, rfl⟩
  have pos (t : τ) (l : ℝ) : 0 < 1 / ((d.failed t).card * ((d.risk t).card * exp l)) := by
    have hc : (0 : ℝ) < (d.failed t).card := by exact_mod_cast card_pos d t
    have hr : (0 : ℝ) < (d.risk t).card := by exact_mod_cast (risk_nonempty d t).card_pos
    positivity
  have c00 : 0 < c₀ := by rw [hc₀]; exact pos _ _
  obtain ⟨C, hC⟩ : ∃ C, C = exp (2 * M) := ⟨_, rfl⟩
  have C0 : 0 < C := by rw [hC]; exact exp_pos _
  obtain ⟨NF, hNF⟩ : ∃ NF : ℝ, NF = ∑ t, ((d.failed t).card : ℝ) := ⟨_, rfl⟩
  obtain ⟨W, hW⟩ : ∃ W, W = NF * (C / c₀) := ⟨_, rfl⟩
  have W0 : 0 ≤ W := by rw [hW, hNF]; exact mul_nonneg (Finset.sum_nonneg fun _ _ => Nat.cast_nonneg _) (by positivity)
  obtain ⟨R, hR⟩ := coef_bounded d hn ha M W
  obtain ⟨X, hX⟩ : ∃ X, X = ∑ i ∈ d.risk t₀, (∑ a, |d.z i a|) * R + W := ⟨_, rfl⟩
  obtain ⟨c₂, hc₂⟩ : ∃ c₂, c₂ = 1 / ((d.failed t₀).card * ((d.risk t₀).card * exp (2 * X))) := ⟨_, rfl⟩
  have c20 : 0 < c₂ := by rw [hc₂]; exact pos _ _
  refine ⟨1 + 2 * C / c₀ + C / (c₀ * c₂), fun s hs β c hb hM => ?_⟩
  by_contra hcon
  push Not at hcon
  have q1 : 0 < 2 * C / c₀ := by positivity
  have q2 : 0 < C / (c₀ * c₂) := by positivity
  have s1 : 1 < s := by linarith
  have ss : s ≤ s ^ 2 := by nlinarith
  have ss0 : 0 < s ^ 2 := by positivity
  -- the trace is small
  have p1 := PL_nonpos d β (s • c)
  have p2 := sq_nonneg' c
  have dt := detAt_ge d s β (s • c)
  have tr0 : 0 ≤ (info d β (s • c)).trace := by
    obtain ⟨j0⟩ : Nonempty (Fin (d.failed t₀).card) := ⟨⟨0, card_pos d t₀⟩⟩
    refine le_trans (mul_nonneg (part_nonneg j0.2 (d.group f₀)) ?_) (part_le_trace d β (s • c) t₀ j0.2 (d.group f₀))
    linarith [part_le_one (d := d) (x := d.pred β (s • c)) j0.2 (d.group f₀)]
  have d1 : 1 ≤ detAt d s β (s • c) := by nlinarith [mul_nonneg ss0.le tr0]
  have l0 : 0 ≤ log (detAt d s β (s • c)) := log_nonneg d1
  have hPL : -M ≤ d.PL β (s • c) := by unfold scaled at hM; linarith
  have dC : detAt d s β (s • c) ≤ C := by
    rw [hC, ← log_le_iff_le_exp (by linarith)]
    unfold scaled at hM; linarith
  have trC : (info d β (s • c)).trace ≤ C / s ^ 2 := by rw [le_div_iff₀ ss0]; linarith
  -- a failure's group has nearly all
  have near (t : τ) {j : ℕ} (hj : j < (d.failed t).card) {f : υ} (hf : f ∈ d.failed t) :
      c₀ ≤ part d (d.pred β (s • c)) t j (d.group f) ∧
        1 - part d (d.pred β (s • c)) t j (d.group f) ≤ C / c₀ / s ^ 2 := by
    have a1 : c₀ ≤ part d (d.pred β (s • c)) t j (d.group f) := by
      refine le_trans ?_ (part_ge d hj (d.sub t hf) (L := L t) fun i hi => ?_)
      · rw [hc₀]; exact ht₁ t
      · have h1 := pred_ge d (d.pred β (s • c)) t hf hi
        have h2 : -M ≤ d.term (d.pred β (s • c)) t := by
          refine hPL.trans ?_
          unfold Cox.PL Cox.partialLik
          rw [← Finset.add_sum_erase _ _ (Finset.mem_univ t)]
          have := Finset.sum_nonpos fun t' (_ : t' ∈ Finset.univ.erase t) => term_nonpos d (d.pred β (s • c)) t'
          linarith
        rw [hL]; simp only; linarith
    refine ⟨a1, ?_⟩
    have a2 := (part_le_trace d β (s • c) t hj (d.group f)).trans trC
    have a3 : 0 ≤ 1 - part d (d.pred β (s • c)) t j (d.group f) := by
      linarith [part_le_one (d := d) (x := d.pred β (s • c)) hj (d.group f)]
    rw [div_div, mul_comm c₀, ← div_div, le_div_iff₀ c00]
    nlinarith [mul_le_mul_of_nonneg_right a1 a3]
  have small : C / c₀ / s ^ 2 < 1 / 2 := by
    rw [div_lt_iff₀ ss0]
    have : 2 * C / c₀ = 2 * (C / c₀) := by ring
    linarith
  -- tied failures are of one group
  have same (t : τ) {f f' : υ} (hf : f ∈ d.failed t) (hf' : f' ∈ d.failed t) : d.group f = d.group f' := by
    by_contra h
    have a := (near t (card_pos d t) hf).2
    have b := (near t (card_pos d t) hf').2
    have e := part_sum (d := d) (x := d.pred β (s • c)) (card_pos d t)
    have : part d (d.pred β (s • c)) t 0 (d.group f) + part d (d.pred β (s • c)) t 0 (d.group f') ≤ 1 := by
      rw [← e, ← Finset.sum_pair h]
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun g _ _ => part_nonneg (card_pos d t) g
    linarith
  -- so the slopes are small, and the effects bounded
  have sl (g : γ) : |FrailtyLaplace.slope d β (s • c) g| ≤ NF * (C / c₀ / s ^ 2) := by
    unfold FrailtyLaplace.slope
    rw [hNF, Finset.sum_mul]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun t _ => ?_)
    obtain ⟨f, hf⟩ := d.some_failed t
    by_cases hg : d.group f = g
    · subst hg
      have e1 : ((d.failed t).filter fun i => d.group i = d.group f) = d.failed t :=
        Finset.filter_true_of_mem fun i hi => same t hi hf
      rw [e1]
      have e2 : ((d.failed t).card : ℝ) - ∑ j ∈ Finset.range (d.failed t).card, part d (d.pred β (s • c)) t j (d.group f) =
          ∑ j ∈ Finset.range (d.failed t).card, (1 - part d (d.pred β (s • c)) t j (d.group f)) := by
        rw [Finset.sum_sub_distrib]; simp
      rw [e2, abs_of_nonneg (Finset.sum_nonneg fun j hj => by
        linarith [part_le_one (d := d) (x := d.pred β (s • c)) (Finset.mem_range.mp hj) (d.group f)])]
      have := Finset.sum_le_card_nsmul _ _ _ fun j (hj : j ∈ Finset.range (d.failed t).card) =>
        (near t (Finset.mem_range.mp hj) hf).2
      simpa using this
    · have e1 : ((d.failed t).filter fun i => d.group i = g) = ∅ :=
        Finset.filter_eq_empty_iff.mpr fun i hi h => hg ((same t hf hi).trans h)
      rw [e1, Finset.card_empty, Nat.cast_zero, zero_sub, abs_neg,
        abs_of_nonneg (Finset.sum_nonneg fun j hj => part_nonneg (Finset.mem_range.mp hj) g)]
      have := Finset.sum_le_card_nsmul _ _ _ fun j (hj : j ∈ Finset.range (d.failed t).card) =>
        show part d (d.pred β (s • c)) t j g ≤ C / c₀ / s ^ 2 by
          have hj := Finset.mem_range.mp hj
          refine le_trans ?_ (near t hj hf).2
          have e := part_sum (d := d) (x := d.pred β (s • c)) hj
          have : part d (d.pred β (s • c)) t j (d.group f) + part d (d.pred β (s • c)) t j g ≤ 1 := by
            rw [← e, ← Finset.sum_pair hg]
            exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun g _ _ => part_nonneg hj g
          linarith
      simpa using this
  have bW (g : γ) : |(s • c) g| ≤ W := by
    rw [Pi.smul_apply, smul_eq_mul, best_slope d hb g, ← mul_assoc, ← sq, abs_mul, abs_of_pos ss0, hW]
    calc s ^ 2 * |FrailtyLaplace.slope d β (s • c) g| ≤ s ^ 2 * (NF * (C / c₀ / s ^ 2)) := by gcongr; exact sl g
      _ = _ := by field_simp
  have bR := hR β (s • c) bW hPL
  -- so the shares are bounded away from 1
  have xb (i : υ) (hi : i ∈ d.risk t₀) : |d.pred β (s • c) i| ≤ X := by
    have R0 : 0 ≤ R := (norm_nonneg β).trans bR
    unfold Cox.pred
    have h1 : |d.z i ⬝ᵥ β| ≤ (∑ a, |d.z i a|) * R := by
      unfold dotProduct
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      rw [Finset.sum_mul]
      refine Finset.sum_le_sum fun a _ => ?_
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left ((norm_le_pi_norm β a).trans bR) (abs_nonneg _)
    have h2 : (∑ a, |d.z i a|) * R ≤ ∑ i ∈ d.risk t₀, (∑ a, |d.z i a|) * R :=
      Finset.single_le_sum (f := fun i => (∑ a, |d.z i a|) * R)
        (fun i _ => mul_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _) R0) hi
    rw [hX]
    exact (abs_add_le _ _).trans (by linarith [bW (d.group i)])
  have last : c₂ ≤ part d (d.pred β (s • c)) t₀ 0 (d.group k₀) := by
    rw [hc₂]
    exact part_ge d (card_pos d t₀) hk₀ fun i hi => by
      linarith [(abs_le.mp (xb i hi)).2, (abs_le.mp (xb k₀ hk₀)).1]
  have two : part d (d.pred β (s • c)) t₀ 0 (d.group k₀) + part d (d.pred β (s • c)) t₀ 0 (d.group f₀) ≤ 1 := by
    rw [← part_sum (d := d) (x := d.pred β (s • c)) (card_pos d t₀), ← Finset.sum_pair hne]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun g _ _ => part_nonneg (card_pos d t₀) g
  have fin := (near t₀ (card_pos d t₀) hf₀).2
  have : c₂ ≤ C / c₀ / s ^ 2 := by linarith
  rw [le_div_iff₀ ss0] at this
  have e : C / (c₀ * c₂) = C / c₀ / c₂ := by rw [div_div]
  have : s ^ 2 ≤ C / (c₀ * c₂) := by rw [e, le_div_iff₀ c20]; linarith
  linarith

/-! ## Theorem 13 -/

lemma part_continuous (t : τ) {j : ℕ} (hj : j < (d.failed t).card) (g : γ) :
    Continuous fun q : ℝ × (χ → ℝ) × (γ → ℝ) => part d (d.pred q.2.1 (q.1 • q.2.2)) t j g := by
  have hx (i : υ) : Continuous fun q : ℝ × (χ → ℝ) × (γ → ℝ) => d.pred q.2.1 (q.1 • q.2.2) i := by
    unfold Cox.pred dotProduct; simp only [Pi.smul_apply, smul_eq_mul]; fun_prop
  unfold part num Cox.denom
  refine Continuous.div ?_ ?_ fun q => (denom_pos d _ t hj).ne'
  · exact continuous_finsetSum _ fun i _ => continuous_const.mul (hx i).rexp
  · exact continuous_finsetSum _ fun i _ => continuous_const.mul (hx i).rexp

lemma detAt_continuous : Continuous fun q : ℝ × (χ → ℝ) × (γ → ℝ) => detAt d q.1 q.2.1 (q.1 • q.2.2) := by
  unfold detAt
  refine Continuous.matrix_det (continuous_matrix fun g h => ?_)
  simp only [Matrix.add_apply, Matrix.smul_apply, info, Matrix.of_apply, smul_eq_mul]
  refine continuous_const.add ((continuous_fst.pow 2).mul (continuous_finsetSum _ fun t _ =>
    continuous_finsetSum _ fun j hj => ?_))
  have hj := Finset.mem_range.mp hj
  exact (Continuous.if_const (g = h) (part_continuous d t hj g) continuous_const).sub
    ((part_continuous d t hj g).mul (part_continuous d t hj h))

lemma lap_eq {s : ℝ} (hn : ∀ v, ¬ d.Separates v) (ha : d.NoAlias) (hs : 0 ≤ s) {β : χ → ℝ} {c : γ → ℝ}
    (h : ∀ β' c', scaled d s β' c' ≤ scaled d s β c) :
    lap d s = scaled d s β c - 1 / 2 * log (detAt d s β (s • c)) := by
  obtain ⟨q, hq, uniq⟩ := best_exists_unique d hn ha hs
  have hb := isBest_of_scaled d h
  have ex : ∃ q, IsBest d s q := ⟨q, hq⟩
  have e : ex.choose = (β, s • c) := (uniq _ ex.choose_spec).trans (uniq _ hb).symm
  have v : bracket d s β (s • c) = scaled d s β c := by
    refine le_antisymm ?_ (scaled_le d s β c)
    rw [bracket_eq d s β hb.1]; exact h _ _
  unfold lap
  rw [dite_eq_left ex, e, v]
  rfl

/-- The points at which `(β, c)` is the best are a closed set. -/
lemma best_closed : IsClosed {q : ℝ × (χ → ℝ) × (γ → ℝ) | ∀ β' c', scaled d q.1 β' c' ≤ scaled d q.1 q.2.1 q.2.2} := by
  have e : {q : ℝ × (χ → ℝ) × (γ → ℝ) | ∀ β' c', scaled d q.1 β' c' ≤ scaled d q.1 q.2.1 q.2.2} =
      ⋂ β' : χ → ℝ, ⋂ c' : γ → ℝ, {q | scaled d q.1 β' c' ≤ scaled d q.1 q.2.1 q.2.2} := by
    ext q; simp only [mem_iInter, mem_ofPred_eq]
  rw [e]
  refine isClosed_iInter fun β' => isClosed_iInter fun c' => ?_
  have in1 : Continuous fun q : ℝ × (χ → ℝ) × (γ → ℝ) => ((q.1, β', c') : ℝ × (χ → ℝ) × (γ → ℝ)) := by fun_prop
  have h1 : Continuous fun q : ℝ × (χ → ℝ) × (γ → ℝ) => scaled d q.1 β' c' := by
    have h := (scaled_continuous d).comp in1
    simp only [Function.comp_def] at h
    exact h
  exact isClosed_le h1 (scaled_continuous d)

/-- **Theorem 13** of `frailty.rst`. If no combination of the covariates separates, and some failure has units of two
groups at risk, then `ℓ_I` has a highest point, at an `s` that is 0 or finite. -/
theorem laplace_best (hn : ∀ v, ¬ d.Separates v) (ha : d.NoAlias)
    (hm : ∃ t, ∃ f ∈ d.failed t, ∃ k ∈ d.risk t, d.group k ≠ d.group f) :
    ∃ s₀, 0 ≤ s₀ ∧ ∀ s, 0 ≤ s → lap d s ≤ lap d s₀ := by
  obtain ⟨β₀, c₀, h₀⟩ := scaled_best d hn ha le_rfl
  obtain ⟨G, hG⟩ : ∃ G : ℝ × (χ → ℝ) × (γ → ℝ) → ℝ,
    G = fun q => scaled d q.1 q.2.1 q.2.2 - 1 / 2 * log (detAt d q.1 q.2.1 (q.1 • q.2.2)) := ⟨_, rfl⟩
  obtain ⟨M, hM⟩ : ∃ M, -M = G (0, β₀, c₀) := ⟨_, neg_neg _⟩
  obtain ⟨S, hS⟩ := s_bounded d hn ha hm M
  obtain ⟨R, hR⟩ := scaled_bounded d hn ha M S
  have pos (q : ℝ × (χ → ℝ) × (γ → ℝ)) : 1 ≤ detAt d q.1 q.2.1 (q.1 • q.2.2) := by
    refine le_trans ?_ (detAt_ge d _ _ _)
    have : 0 ≤ (info d q.2.1 (q.1 • q.2.2)).trace := by
      rw [trace_eq]
      refine Finset.sum_nonneg fun t _ => Finset.sum_nonneg fun j hj => Finset.sum_nonneg fun g _ => ?_
      have hj := Finset.mem_range.mp hj
      exact mul_nonneg (part_nonneg hj g) (by linarith [part_le_one (d := d) (x := d.pred q.2.1 (q.1 • q.2.2)) hj g])
    nlinarith [mul_nonneg (sq_nonneg q.1) this]
  have cG : Continuous G := by
    rw [hG]
    exact (scaled_continuous d).sub (continuous_const.mul ((detAt_continuous d).log fun q => by linarith [pos q]))
  -- the best points at which the criterion is no lower than without a variance
  obtain ⟨K, hK⟩ : ∃ K : Set (ℝ × (χ → ℝ) × (γ → ℝ)), ∀ q, q ∈ K ↔
      0 ≤ q.1 ∧ (∀ β' c', scaled d q.1 β' c' ≤ scaled d q.1 q.2.1 q.2.2) ∧ -M ≤ G q := ⟨{q | _}, fun q => Iff.rfl⟩
  have closed : IsClosed K := by
    have e : K = {q | 0 ≤ q.1} ∩ ({q | ∀ β' c', scaled d q.1 β' c' ≤ scaled d q.1 q.2.1 q.2.2} ∩ {q | -M ≤ G q}) :=
      Set.ext fun q => hK q
    rw [e]
    exact (isClosed_le continuous_const continuous_fst).inter ((best_closed d).inter (isClosed_le continuous_const cG))
  have low (q : ℝ × (χ → ℝ) × (γ → ℝ)) : G q ≤ scaled d q.1 q.2.1 q.2.2 := by
    rw [hG]; simp only; linarith [log_nonneg (pos q)]
  have sub : K ⊆ Icc (0 : ℝ) S ×ˢ (Metric.closedBall (0 : χ → ℝ) R ×ˢ Metric.closedBall (0 : γ → ℝ) (1 + 2 * |M|)) := by
    intro q hq
    obtain ⟨h1, h2, h3⟩ := (hK q).mp hq
    have hs : q.1 ≤ S := hS q.1 h1 q.2.1 q.2.2 h2 (by rw [hG] at h3; exact h3)
    obtain ⟨h4, h5⟩ := hR q.1 ⟨h1, hs⟩ q.2.1 q.2.2 (h3.trans (low q))
    exact ⟨⟨h1, hs⟩, mem_closedBall_zero_iff.mpr h4, mem_closedBall_zero_iff.mpr h5⟩
  have big : IsCompact (Icc (0 : ℝ) S ×ˢ (Metric.closedBall (0 : χ → ℝ) R ×ˢ
      Metric.closedBall (0 : γ → ℝ) (1 + 2 * |M|))) :=
    isCompact_Icc.prod ((isCompact_closedBall _ _).prod (isCompact_closedBall _ _))
  have comp : IsCompact K := big.of_isClosed_subset closed sub
  have h0K : (0, β₀, c₀) ∈ K := (hK _).mpr ⟨le_rfl, h₀, hM.le⟩
  obtain ⟨q, hq, top⟩ := comp.exists_isMaxOn ⟨_, h0K⟩ cG.continuousOn
  obtain ⟨h1, h2, h3⟩ := (hK q).mp hq
  refine ⟨q.1, h1, fun s hs => ?_⟩
  have eq : lap d q.1 = G q := by rw [lap_eq d hn ha h1 h2, hG]
  obtain ⟨β, c, hb⟩ := scaled_best d hn ha hs
  have es : lap d s = G (s, β, c) := by rw [lap_eq d hn ha hs hb, hG]
  rw [eq, es]
  by_cases h : -M ≤ G (s, β, c)
  · exact top ((hK _).mpr ⟨hs, hb, h⟩)
  · linarith

#print axioms laplace_best

end Surpyval.FrailtyLaplaceBest
