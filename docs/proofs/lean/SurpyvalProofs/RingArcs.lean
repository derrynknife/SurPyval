import SurpyvalProofs.RingTurns
import SurpyvalProofs.TurningCount

/-!
# The turns from finitely many values

(2) of `docs/proofs/turning_count.rst`, after Theorem 3. The way from `0` to `π` is cut into arcs. On each the slope `H` is nearer to a line than the line is
to 0. Then the turns of `H` are had from the ends of the lines (`turns_by_arcs`), and the sum is `π` times a whole number.
-/

open Set Filter Topology Complex
open scoped Real ComplexConjugate

namespace Surpyval.RingTurns

lemma near_right {H Z : ℂ} (h : ‖H - Z‖ < ‖Z‖) : 0 < (H / Z).re := by
  have Z0 : Z ≠ 0 := by rintro rfl; rw [norm_zero] at h; exact (norm_nonneg _).not_gt h
  refine Turning.right_half ?_
  rw [div_sub_one Z0, norm_div]; exact (div_lt_one (norm_pos_iff.mpr Z0)).mpr h

lemma near_ne {H Z : ℂ} (h : ‖H - Z‖ < ‖Z‖) : H ≠ 0 ∧ Z ≠ 0 := by
  have := near_right h
  constructor <;> rintro rfl <;> simp at this

lemma arg_back {z : ℂ} (h : 0 < z.re) : (z⁻¹).arg = -z.arg := by
  rw [arg_inv, ite_eq_right]
  intro e
  have := abs_arg_lt_pi_div_two_iff.mpr (Or.inl h)
  rw [e, abs_of_pos Real.pi_pos] at this; linarith [Real.pi_pos]

/-- **One arc.** The line is `C + θ S`. -/
lemma one_arc {H L : ℝ → ℂ} (cH : Continuous H) (cL : Continuous L) (eL : ∀ θ, exp (L θ) = H θ) {a b : ℝ} (hab : a ≤ b) (C S : ℂ)
    (near : ∀ θ ∈ Icc a b, ‖H θ - (C + θ * S)‖ < ‖C + θ * S‖) :
    (L b - L a).im = ((C + a * S) / H a).arg + ((C + b * S) / (C + a * S)).arg + (H b / (C + b * S)).arg := by
  have ma : a ∈ Icc a b := ⟨le_rfl, hab⟩
  have mb : b ∈ Icc a b := ⟨hab, le_rfl⟩
  have line : ∀ θ ∈ Icc a b, (C + θ * S) / (C + a * S) ∈ slitPlane := fun θ hθ => by
    by_contra hc
    rw [mem_slitPlane_iff] at hc
    push Not at hc
    set z := (C + θ * S) / (C + a * S) with hz
    have a0 := (near_ne (near a ma)).2
    have ez : z = ((-(-z.re) : ℝ) : ℂ) := by apply Complex.ext <;> simp [hc.2]
    have cc : 0 ≤ -z.re := by linarith [hc.1]
    set c := -z.re with hcdef
    have l1 : C + θ * S = -c * (C + a * S) := by
      have : C + θ * S = z * (C + a * S) := (div_mul_cancel₀ _ a0).symm
      rw [this]; conv_lhs => rw [ez]
      push_cast; ring
    have p1 : (0:ℝ) < 1 + c := by linarith
    refine (near_ne (near (a + (θ - a) / (1 + c)) ⟨?_, ?_⟩)).2 ?_
    · have := div_nonneg (sub_nonneg.mpr hθ.1) p1.le; linarith
    · have := div_le_self (sub_nonneg.mpr hθ.1) (show 1 ≤ 1 + c by linarith); linarith [hθ.2]
    · have q : (1 + c : ℂ) ≠ 0 := by exact_mod_cast p1.ne'
      have : C + ((a + (θ - a) / (1 + c) : ℝ) : ℂ) * S = (c * (C + a * S) + (C + θ * S)) / (1 + c) := by
        push_cast; field_simp; ring
      rw [this, l1]; simp
  have cl : Continuous fun θ : ℝ => C + θ * S := by fun_prop
  have ne : ∀ θ : Icc a b, C + (θ : ℝ) * S ≠ 0 := fun θ => (near_ne (near θ θ.2)).2
  have a0 := ne ⟨a, ma⟩
  have : PreconnectedSpace (Icc a b) := isPreconnected_iff_preconnectedSpace.mp isPreconnected_Icc
  have same := logs_differ (X := Icc a b) (L := fun θ => log (H θ / (C + (θ : ℝ) * S)) + log ((C + (θ : ℝ) * S) / (C + a * S))) (L' := fun θ => L θ - log (C + a * S))
    (((cH.comp continuous_subtypeVal).div (cl.comp continuous_subtypeVal) ne).clog (fun θ => Or.inl (near_right (near θ θ.2))) |>.add
      (((cl.comp continuous_subtypeVal).div_const _).clog fun θ => line θ θ.2))
    ((cL.comp continuous_subtypeVal).sub continuous_const)
    (fun θ => by
      rw [exp_add, exp_sub, eL, exp_log a0, exp_log (slitPlane_ne_zero (line θ θ.2)), exp_log (slitPlane_ne_zero (Or.inl (near_right (near θ θ.2))))]
      have := ne θ; field_simp) ⟨b, mb⟩ ⟨a, ma⟩
  simp only [div_self a0, log_one, add_zero] at same
  have im := congrArg Complex.im same
  simp only [sub_im, add_im, log_im] at im
  have back := arg_back (near_right (near a ma))
  rw [inv_div] at back
  rw [sub_im, back]; linarith

/-- The sum of (2), without the two ends: the arcs, and the steps from arc to arc. -/
noncomputable def arcSum (P Q : ℕ → ℂ) (m : ℕ) : ℝ := ∑ i ∈ Finset.range (m + 1), (Q i / P i).arg + ∑ i ∈ Finset.range m, (P (i + 1) / Q i).arg

lemma all_arcs {H L : ℝ → ℂ} (cH : Continuous H) (cL : Continuous L) (eL : ∀ θ, exp (L θ) = H θ) (t : ℕ → ℝ) (C S : ℕ → ℂ) (m : ℕ)
    (order : ∀ i ≤ m, t i ≤ t (i + 1)) (near : ∀ i ≤ m, ∀ θ ∈ Icc (t i) (t (i + 1)), ‖H θ - (C i + θ * S i)‖ < ‖C i + θ * S i‖) :
    (L (t (m + 1)) - L (t 0)).im = ((C 0 + t 0 * S 0) / H (t 0)).arg + arcSum (fun i => C i + t i * S i) (fun i => C i + t (i + 1) * S i) m +
      (H (t (m + 1)) / (C m + t (m + 1) * S m)).arg := by
  induction m with
  | zero =>
    rw [one_arc cH cL eL (order 0 le_rfl) _ _ (near 0 le_rfl)]
    simp [arcSum]
  | succ m ih =>
    have old := ih (fun i hi => order i (by omega)) fun i hi => near i (by omega)
    have new := one_arc cH cL eL (order (m + 1) le_rfl) _ _ (near (m + 1) le_rfl)
    have step := (Turning.turn_adds (H := H (t (m + 1))) (near m (by omega) _ ⟨order m (by omega), le_rfl⟩) (near (m + 1) le_rfl _ ⟨le_rfl, order (m + 1) le_rfl⟩)).2
    have e : (L (t (m + 1 + 1)) - L (t 0)).im = (L (t (m + 1 + 1)) - L (t (m + 1))).im + (L (t (m + 1)) - L (t 0)).im := by simp only [sub_im]; ring
    rw [e, old, new]
    unfold arcSum
    rw [Finset.sum_range_succ _ (m + 1), Finset.sum_range_succ (fun i => ((fun i => C i + (t i : ℂ) * S i) (i + 1) / (fun i => C i + (t (i + 1) : ℂ) * S i) i).arg) m]
    simp only [step]
    ring

/-- Where `H` is imaginary its direction is that of the point of the axis next to the end of the line. -/
lemma axis_end {H Z : ℂ} (h : ‖H - Z‖ < ‖Z‖) (hH : H.re = 0) : (Z / H).arg = (Z / (Z.im * I)).arg ∧ (H / Z).arg = (Z.im * I / Z).arg := by
  obtain ⟨H0, Z0⟩ := near_ne h
  have eH : H = H.im * I := by apply Complex.ext <;> simp [hH]
  have pos : 0 < H.im * Z.im := by
    have r := near_right h
    rw [div_eq_mul_inv, inv_def, mul_re] at r
    simp only [mul_re, conj_re, ofReal_re, conj_im, ofReal_im, hH, zero_mul, mul_zero, sub_zero, mul_im, zero_sub, zero_add] at r
    have n := inv_pos.mpr (normSq_pos.mpr Z0)
    by_contra hc
    nlinarith [mul_nonneg (neg_nonneg.mpr (not_lt.mp hc)) n.le]
  have hz : Z.im ≠ 0 := fun e => by rw [e, mul_zero] at pos; exact lt_irrefl _ pos
  have hh : H.im ≠ 0 := fun e => by rw [e, zero_mul] at pos; exact lt_irrefl _ pos
  have q : 0 < Z.im / H.im := by rw [div_eq_mul_inv, ← div_eq_mul_inv]; rcases mul_pos_iff.mp pos with k | k; exacts [div_pos k.2 k.1, div_pos_of_neg_of_neg k.2 k.1]
  have cz : (Z.im : ℂ) ≠ 0 := ofReal_ne_zero.mpr hz
  have ch : (H.im : ℂ) ≠ 0 := ofReal_ne_zero.mpr hh
  constructor
  · have e : Z / H = ((Z.im / H.im : ℝ) : ℂ) * (Z / (Z.im * I)) := by
      refine (congrArg (Z / ·) eH).trans ?_
      push_cast; field_simp
    rw [e, Complex.arg_ofReal_mul q _]
  · have e : Z.im * I / Z = ((Z.im / H.im : ℝ) : ℂ) * (H / Z) := by
      refine Eq.trans ?_ (congrArg (fun y => ((Z.im / H.im : ℝ) : ℂ) * (y / Z)) eH).symm
      push_cast; field_simp
    rw [e, Complex.arg_ofReal_mul q _]

/-- **Theorem 3: half turns.** `H` is not 0, comes back to its start after `2 π`, and `H (-θ) = - conj (H θ)`. Then it is imaginary at `0` and `π`. And it turns round 0 `n` times if and only if its argument, followed from `0` to `π`, grows by `n` half turns (`L` is a log of `H` that is continuous, and its imaginary part the argument). -/
theorem half_turns {H : ℝ → ℂ} (round : ∀ θ, H (θ + 2 * π) = H θ) (mirror : ∀ θ, H (-θ) = -conj (H θ)) {L : ℝ → ℂ} (cL : Continuous L) (eL : ∀ θ, exp (L θ) = H θ) :
    (H 0).re = 0 ∧ (H π).re = 0 ∧ L (2 * π) - L 0 = 2 * ((L π).im - (L 0).im : ℝ) * I ∧ (∃ n : ℤ, (L π).im - (L 0).im = π * n) ∧ ∀ n : ℤ, Turns H n ↔ (L π).im - (L 0).im = π * n := by
  have re0 : (H 0).re = 0 := by have := congrArg Complex.re (mirror 0); simp at this; linarith
  have re1 : (H π).re = 0 := by
    have a := mirror π
    have b := round (-π)
    rw [show -π + 2 * π = π by ring, a] at b
    have := congrArg Complex.re b; simp at this; linarith
  have a := logs_differ (L := fun θ => L (θ + 2 * π)) (L' := L) (by fun_prop) cL (fun θ => by simp only [eL, round]) (-π) 0
  have b := logs_differ (L := fun θ => conj (L (-θ)) + π * I) (L' := L) (by fun_prop) cL
    (fun θ => by rw [exp_add, exp_pi_mul_I, exp_conj, eL, eL, mirror]; simp) π 0
  simp only [show -π + 2 * π = π by ring, zero_add, neg_zero] at a b
  have full : L (2 * π) - L 0 = 2 * ((L π).im - (L 0).im : ℝ) * I := by
    have b' := congrArg conj b
    simp only [map_sub, map_add, conj_conj, map_mul, conj_ofReal, conj_I] at b'
    have i0 := sub_conj (L 0)
    have i1 := sub_conj (L π)
    push_cast at i0 i1 ⊢
    linear_combination -a - b' + i1 - i0
  have grow : ∀ n : ℤ, L (2 * π) - L 0 = n * (2 * π * I) ↔ (L π).im - (L 0).im = π * n := fun n => by
    rw [full]
    constructor
    · intro e
      have := congrArg Complex.im e
      simp at this
      linarith
    · intro e; rw [e]; push_cast; ring
  obtain ⟨n, hn⟩ : ∃ n : ℤ, L (2 * π) - L 0 = n * (2 * π * I) := by
    refine exp_eq_one_iff.mp ?_
    have := round 0
    rw [zero_add] at this
    rw [exp_sub, eL, eL, this, div_self (by rw [← eL]; exact exp_ne_zero _)]
  have T : Turns H n := ⟨L, cL, eL, hn⟩
  refine ⟨re0, re1, full, ⟨n, (grow n).mp hn⟩, fun m => ⟨fun Tm => ?_, fun e => ⟨L, cL, eL, (grow m).mpr e⟩⟩⟩
  rw [Tm.unique T]; exact (grow n).mp hn

/-- **(2): the turns from finitely many values.** `H` comes back to its start after `2 π`, and `H (-θ) = - conj (H θ)`, so it is imaginary at `0` and `π`. The way from `0` to `π` is
cut at the `t i`, and on each arc `H` is nearer to a line than the line is to 0. The sum of the principal values, over the ends of the lines from the first to the last, with the points of the
imaginary axis next to these, is `π` times a whole number `n`, and `H` turns round 0 `n` times. -/
theorem turns_by_arcs {H : ℝ → ℂ} (cH : Continuous H) (round : ∀ θ, H (θ + 2 * π) = H θ) (mirror : ∀ θ, H (-θ) = -conj (H θ)) (t : ℕ → ℝ) (C S : ℕ → ℂ) (m : ℕ)
    (t0 : t 0 = 0) (t1 : t (m + 1) = π) (order : ∀ i ≤ m, t i ≤ t (i + 1)) (near : ∀ i ≤ m, ∀ θ ∈ Icc (t i) (t (i + 1)), ‖H θ - (C i + θ * S i)‖ < ‖C i + θ * S i‖) :
    ∃ n : ℤ, (C 0 / ((C 0).im * I)).arg + arcSum (fun i => C i + t i * S i) (fun i => C i + t (i + 1) * S i) m + ((C m + π * S m).im * I / (C m + π * S m)).arg = π * n ∧ Turns H n := by
  -- not 0 anywhere
  have half : ∀ θ ∈ Icc 0 π, H θ ≠ 0 := fun θ hθ => by
    have find : ∀ j ≤ m, θ ≤ t (j + 1) → ∃ i ≤ j, θ ∈ Icc (t i) (t (i + 1)) := fun j => by
      induction j with
      | zero => exact fun _ h => ⟨0, le_rfl, by rw [t0]; exact hθ.1, h⟩
      | succ j ih =>
        intro hj h
        rcases le_total θ (t (j + 1)) with k | k
        · obtain ⟨i, hi, k⟩ := ih (by omega) k; exact ⟨i, by omega, k⟩
        · exact ⟨j + 1, le_rfl, k, h⟩
    obtain ⟨i, hi, k⟩ := find m le_rfl (by rw [t1]; exact hθ.2)
    exact (near_ne (near i hi θ k)).1
  have H0 : ∀ θ, H θ ≠ 0 := fun θ => by
    have per : Function.Periodic H (2 * π) := round
    obtain ⟨y, hy, e⟩ := per.exists_mem_Ico₀ Real.two_pi_pos θ
    rw [e]
    rcases le_total y π with k | k
    · exact half y ⟨hy.1, k⟩
    · have a := half (2 * π - y) ⟨by linarith [hy.2], by linarith⟩
      have b := mirror (2 * π - y)
      have c := round (-(2 * π - y))
      rw [show -(2 * π - y) + 2 * π = y by ring, b] at c
      rw [c]; simpa using a
  obtain ⟨L, cL, eL⟩ := log_along cH H0
  have way := all_arcs cH cL eL t C S m order near
  rw [t0, t1] at way
  obtain ⟨re0, re1, -, ⟨n, hn⟩, turns⟩ := half_turns round mirror cL eL
  have e0 := (axis_end (near 0 (Nat.zero_le _) 0 (by rw [← t0]; exact ⟨le_rfl, order 0 (Nat.zero_le _)⟩)) re0).1
  have e1 := (axis_end (near m le_rfl π (by rw [← t1]; exact ⟨order m le_rfl, le_rfl⟩)) re1).2
  rw [e0, e1] at way
  simp only [ofReal_zero, zero_mul, add_zero] at way
  refine ⟨n, ?_, (turns n).mpr hn⟩
  rw [sub_im] at way
  linarith

end Surpyval.RingTurns

#print axioms Surpyval.RingTurns.half_turns
#print axioms Surpyval.RingTurns.turns_by_arcs
