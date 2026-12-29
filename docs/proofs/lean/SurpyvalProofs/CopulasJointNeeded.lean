import SurpyvalProofs.CopulasJointFourteen

/-!
# The condition of Theorem 14 cannot simply be dropped

`docs/proofs/copulas.rst`, after Theorem 14: the Clayton with Weibull margins has no best answer for the
three log ages `(0, 0)`, `(1, 1)`, `(2, 2.05)`.
-/

open Real Set Filter Topology

namespace Surpyval.CopulasJoint

open FirstPageLaw FirstPageMembers CopulasRows CopulasFar
open CopulasGauss (Score)
open CopulasFrankTwo (told)

/-- The Clayton's density. -/
lemma clayton_den {t u v : ℝ} (ht : 0 < t) :
    (claytonAll t).like ⟨[u, v], []⟩
      = u ^ (-t - 1) * v ^ (-t - 1) * ((1 + t) * (u ^ (-t) + v ^ (-t) - 1) ^ (-(1 / t) - 2)) := by
  simp only [claytonAll, ite_eq_right ht.ne', Gen.like, clayton, rng, List.map_cons, List.map_nil,
    List.prod_cons, List.prod_nil, List.sum_cons, List.sum_nil, List.length_cons, List.length_nil,
    Finset.prod_range_succ, Finset.prod_range_zero]
  have : 1 + t * ((u ^ (-t) - 1) / t + ((v ^ (-t) - 1) / t + 0)) = u ^ (-t) + v ^ (-t) - 1 := by field_simp; ring
  rw [this]
  norm_num

/-- On the diagonal it is at least `(1 + θ) / 8`. -/
lemma clayton_diag {t u : ℝ} (ht : 1 ≤ t) (hu : u ∈ Ioo (0 : ℝ) 1) :
    (1 + t) / 8 ≤ (claytonAll t).like ⟨[u, u], []⟩ := by
  have t0 : 0 < t := by linarith
  rw [clayton_den t0]
  obtain ⟨u0, u1⟩ := hu
  set w := u ^ (-t) with hw
  have w1 : 1 ≤ w := one_le_rpow_of_pos_of_le_one_of_nonpos u0 u1.le (by linarith)
  have w0 : 0 < w := by linarith
  have e1 : u ^ (-t - 1) = w * u⁻¹ := by rw [rpow_sub u0, rpow_one, div_eq_mul_inv]
  have e2 : (2 * w) ^ (-(1 / t) - 2) ≤ (w + w - 1) ^ (-(1 / t) - 2) :=
    rpow_le_rpow_of_nonpos (by linarith) (by linarith) (by have : 0 < 1 / t := by positivity
                                                           linarith)
  have e3 : (2 * w) ^ (-(1 / t) - 2) = 2 ^ (-(1 / t)) * u * ((2 * w) ^ 2)⁻¹ := by
    rw [rpow_sub (by positivity), mul_rpow two_pos.le w0.le, hw, ← rpow_mul u0.le,
      show -t * -(1 / t) = 1 by field_simp, rpow_one, div_eq_mul_inv]
    norm_num
  have e4 : (1 / 2 : ℝ) ≤ 2 ^ (-(1 / t)) := by
    have : (2 : ℝ) ^ (-1 : ℝ) ≤ 2 ^ (-(1 / t)) := by
      refine rpow_le_rpow_of_exponent_le one_le_two ?_
      rw [neg_le_neg_iff, div_le_one t0]; exact ht
    rw [rpow_neg_one] at this; linarith
  have i1 : 1 ≤ u⁻¹ := (one_le_inv₀ u0).mpr u1.le
  rw [e1]
  calc (1 + t) / 8 ≤ (1 + t) / 8 * u⁻¹ := le_mul_of_one_le_right (by positivity) i1
    _ = w * u⁻¹ * (w * u⁻¹) * ((1 + t) * (1 / 2 * u * ((2 * w) ^ 2)⁻¹)) := by field_simp; norm_num
    _ ≤ w * u⁻¹ * (w * u⁻¹) * ((1 + t) * (w + w - 1) ^ (-(1 / t) - 2)) := by
        refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (le_trans ?_ e2) (by linarith)) (by positivity)
        rw [e3]
        exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right e4 u0.le) (by positivity)

/-- Next to 1 it is of the order of `θ`. -/
lemma clayton_near {t u v : ℝ} (ht : 2 ≤ t) (hu : 1 - 1 / t ≤ u) (hu1 : u < 1) (huv : u ≤ v) (hv : v < 1) :
    (1 + t) * (2 * exp 2) ^ (-3 : ℝ) ≤ (claytonAll t).like ⟨[u, v], []⟩ := by
  have t0 : 0 < t := by linarith
  have it : 1 / t ≤ 1 / 2 := one_div_le_one_div_of_le two_pos ht
  have i0 : 0 < 1 / t := by positivity
  have u0 : 0 < u := by linarith
  have v0 : 0 < v := by linarith
  have one : ∀ x, u ≤ x → x < 1 → 1 ≤ x ^ (-t) ∧ x ^ (-t) ≤ exp 2 ∧ 1 ≤ x ^ (-t - 1) := by
    intro x hx x1
    have x0 := u0.trans_le hx
    refine ⟨one_le_rpow_of_pos_of_le_one_of_nonpos x0 x1.le (by linarith), ?_,
      one_le_rpow_of_pos_of_le_one_of_nonpos x0 x1.le (by linarith)⟩
    rw [rpow_def_of_pos x0, exp_le_exp]
    have := neg_log_le (y := 1 - x) (by linarith) (by linarith)
    rw [show 1 - (1 - x) = x by ring] at this
    have a := mul_le_mul_of_nonneg_left this t0.le
    have b := mul_le_mul_of_nonneg_left (show 1 - x ≤ 1 / t by linarith) t0.le
    rw [mul_one_div_cancel t0.ne'] at b
    linarith
  obtain ⟨a1, a2, a3⟩ := one u le_rfl hu1
  obtain ⟨b1, b2, b3⟩ := one v huv hv
  rw [clayton_den t0]
  have s : (2 * exp 2) ^ (-3 : ℝ) ≤ (u ^ (-t) + v ^ (-t) - 1) ^ (-(1 / t) - 2) :=
    calc (2 * exp 2) ^ (-3 : ℝ) ≤ (u ^ (-t) + v ^ (-t) - 1) ^ (-3 : ℝ) :=
          rpow_le_rpow_of_nonpos (by linarith) (by linarith) (by norm_num)
      _ ≤ _ := rpow_le_rpow_of_exponent_le (by linarith) (by linarith)
  have p : 1 ≤ u ^ (-t - 1) * v ^ (-t - 1) := by nlinarith
  have q : 0 < (u ^ (-t) + v ^ (-t) - 1) ^ (-(1 / t) - 2) := rpow_pos_of_pos (by linarith) _
  calc (1 + t) * (2 * exp 2) ^ (-3 : ℝ) ≤ (1 + t) * (u ^ (-t) + v ^ (-t) - 1) ^ (-(1 / t) - 2) :=
        mul_le_mul_of_nonneg_left s (by linarith)
    _ ≤ _ := le_mul_of_one_le_left (by positivity) p

/-- The page's exponent is above 0.58. -/
lemma exponent_above : 0.58 < 2 - 2 * exp (-4) - 2 * exp (-2) - exp 0.1 := by
  have e := exp_one_gt_d9
  have e2 : exp 2 = exp 1 * exp 1 := by rw [← exp_add]; norm_num
  have a : exp (-2) < 0.1354 := by
    rw [exp_neg, inv_lt_comm₀ (exp_pos _) (by norm_num), e2]; norm_num at e ⊢; nlinarith
  have b : exp (-4) = exp (-2) * exp (-2) := by rw [← exp_add]; norm_num
  have c : exp 0.1 ≤ 1 / 0.9 := by
    have := add_one_le_exp (-0.1 : ℝ)
    rw [exp_neg] at this
    rw [le_div_iff₀ (by norm_num)]
    have := mul_le_mul_of_nonneg_left this (exp_pos (0.1 : ℝ)).le
    rw [mul_inv_cancel₀ (exp_pos _).ne'] at this
    norm_num at this ⊢; linarith
  have p := exp_pos (-2 : ℝ)
  rw [b]; norm_num at a c ⊢; nlinarith

/-- **The condition cannot simply be dropped** (copulas.rst, after Theorem 14): the Clayton with Weibull
margins has no best answer for the three log ages `(0, 0)`, `(1, 1)`, `(2, 2.05)`. -/
theorem fourteen_needed : ¬JointBest smallest (Ici 0) (byGen smallest claytonAll)
    ![.at 0, .at 1, .at 2] ![.at 0, .at 1, .at 2.05] fun _ : Fin 3 => 1 := by
  rintro ⟨p, -, best⟩
  set B := jointLik smallest (byGen smallest claytonAll) ![.at 0, .at 1, .at 2] ![.at 0, .at 1, .at 2.05]
    (fun _ : Fin 3 => 1) p
  set K := 2 - 2 * exp (-4) - 2 * exp (-2) - exp 0.1 with hK
  have K0 : 0 < K := by have := exponent_above; norm_num at this; linarith
  -- a lower bound along the way
  have low : ∀ t, exp 1 ≤ t → K * log t + (2 * log (1 / 8) + log ((2 * exp 2) ^ (-3 : ℝ)) - 20) ≤ B := by
    intro t ht
    have t2 : 2 ≤ t := by have := exp_one_gt_d9; norm_num at this; linarith
    have t0 : 0 < t := by linarith
    set l := log t with hl
    have l1 : 1 ≤ l := by rw [hl, le_log_iff_exp_le t0]; exact ht
    have l0 : 0 < l := by linarith
    set m := 2 - log l / 2 with hm
    refine le_trans ?_ (best (m, 1 / 2, m, 1 / 2, t) ⟨by norm_num, by norm_num, mem_Ici.mpr t0.le⟩)
    have place : ∀ y : ℝ, (y - m) / (1 / 2) = 2 * y - 4 + log l := fun y => by rw [hm]; ring
    have ez : ∀ y : ℝ, exp (2 * y - 4 + log l) = exp (2 * y - 4) * l := fun y => by rw [exp_add, exp_log l0]
    -- the margins
    have own : ∀ y : ℝ, 2 * y - 4 + log l - exp (2 * y - 4) * l ≤ ownLog smallest m (1 / 2) (.at y) := by
      intro y
      have : log (smallest.φ (2 * y - 4 + log l)) = 2 * y - 4 + log l - exp (2 * y - 4) * l := by
        rw [FirstPageLaw.Law.φ, log_exp, ← ez]; rfl
      simp only [ownLog]
      rw [place, this]
      have : log (1 / 2 : ℝ) ≤ 0 := log_nonpos (by norm_num) (by norm_num)
      linarith
    have ll := log_nonneg l1
    have F : ∀ y : ℝ, smallest.F (2 * y - 4 + log l) = 1 - exp (-(exp (2 * y - 4) * l)) := fun y => by
      rw [← ez]; rfl
    -- the copula
    have c1 : ∀ y : ℝ, log (1 + t) + log (1 / 8) ≤ log (byGen smallest claytonAll t
        (put m (1 / 2) (.at y)) (put m (1 / 2) (.at y))) := by
      intro y
      rw [← log_mul (by linarith) (by norm_num)]
      refine log_le_log (by positivity) ?_
      have := clayton_diag (t := t) (by linarith) (F_mem smallest ((y - m) / (1 / 2)))
      simp only [byGen, put, toSide, told]; linarith
    have c2 : log (1 + t) + log ((2 * exp 2) ^ (-3 : ℝ)) ≤ log (byGen smallest claytonAll t
        (put m (1 / 2) (.at 2)) (put m (1 / 2) (.at 2.05))) := by
      rw [← log_mul (by linarith) (rpow_pos_of_pos (by positivity) _).ne']
      refine log_le_log (mul_pos (by linarith) (rpow_pos_of_pos (by positivity) _)) ?_
      simp only [byGen, put, toSide, told, place]
      refine clayton_near t2 (le_of_eq ?_) (smallest.F_lt_one _) (smallest.F_mono.monotone (by norm_num))
        (smallest.F_lt_one _)
      rw [F]
      norm_num
      rw [exp_neg, hl, exp_log t0]
    have lt : l ≤ log (1 + t) := log_le_log t0 (by linarith)
    simp only [jointLik, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.cons_val, one_mul]
    have o1 := own 0
    have o2 := own 1
    have o3 := own 2
    have o4 := own 2.05
    have d1 := c1 0
    have d2 := c1 1
    norm_num at o1 o2 o3 o4
    rw [hK]
    norm_num at d1 d2 c2 ⊢
    nlinarith
  -- it has no bound
  have far := (tendsto_atTop_add_const_right atTop (2 * log (1 / 8) + log ((2 * exp 2) ^ (-3 : ℝ)) - 20)
    (tendsto_log_atTop.const_mul_atTop K0))
  obtain ⟨t, h1, h2⟩ := ((far.eventually_gt_atTop B).and (eventually_ge_atTop (exp 1))).exists
  exact absurd (low t h2) (not_le.mpr h1)

/-- Its rows: two of the three are on one line, all three are not, so `N = 3` and `m = 2`. -/
theorem needed_rows : ¬OnLine (![0, 1, 2] : Fin 3 → ℝ) ![0, 1, 2.05] univ ∧
    ∀ i j : Fin 3, OnLine (![0, 1, 2] : Fin 3 → ℝ) ![0, 1, 2.05] {i, j} := by
  constructor
  · rintro ⟨a, b, c, ab, h⟩
    have h0 := h 0 (mem_univ _)
    have h1 := h 1 (mem_univ _)
    have h2 := h 2 (mem_univ _)
    norm_num at h0 h1 h2
    rcases ab with k | k <;> exact k (by linarith)
  · intro i j
    set x : Fin 3 → ℝ := ![0, 1, 2]
    set y : Fin 3 → ℝ := ![0, 1, 2.05]
    by_cases e : x i = x j ∧ y i = y j
    · refine ⟨1, 0, -x i, Or.inl one_ne_zero, fun k hk => ?_⟩
      rcases hk with rfl | hk
      · ring
      · rw [mem_singleton_iff.mp hk, e.1]; ring
    · refine ⟨y j - y i, x i - x j, x j * y i - x i * y j, ?_, fun k hk => ?_⟩
      · by_contra h
        push Not at h
        exact e ⟨by linarith [h.2], by linarith [h.1]⟩
      · rcases hk with rfl | hk
        · ring
        · rw [mem_singleton_iff.mp hk]; ring

end Surpyval.CopulasJoint

#print axioms Surpyval.CopulasJoint.fourteen_needed
#print axioms Surpyval.CopulasJoint.needed_rows
