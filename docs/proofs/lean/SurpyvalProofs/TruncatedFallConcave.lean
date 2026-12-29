import SurpyvalProofs.TruncatedLimitsReached
import SurpyvalProofs.GeneralBest

/-!
# The law that falls: concave in its rate

The section *The limits* of `docs/proofs/truncated.rst`: `X_+ (H)`, what the log-likelihood tends to with the density `exp (-H y)`, is concave in `H`, and so is its mirror image. The variance of a law `exp (-H y)` cut
to a stretch grows with the length of the stretch (`bend_falls`). SurPyval finds the highest of these limits with that: it lies below any tangent.
-/

open Real Set

namespace Surpyval.TruncatedFallConcave

open TruncatedDefinitions TruncatedLimits TruncatedLimitsRight GeneralBest

/-- The variance of the law `exp (-H y)` on a stretch of the length `d` is `1 / H ^ 2` less this. -/
noncomputable def bend (d H : ℝ) : ℝ := d ^ 2 * exp (H * d) / (exp (H * d) - 1) ^ 2

lemma sinh_line {t T : ℝ} (h0 : 0 < t) (h : t ≤ T) : T * sinh t ≤ t * sinh T := by
  have hT : 0 < T := h0.trans_le h
  have c : ConvexOn ℝ (Ici 0) sinh := by
    refine MonotoneOn.convexOn_of_deriv (convex_Ici 0) continuous_sinh.continuousOn differentiable_sinh.differentiableOn ?_
    rw [interior_Ici, Real.deriv_sinh]
    intro x hx y hy hxy
    exact cosh_le_cosh.mpr (by rwa [abs_of_pos hx, abs_of_pos hy])
  have := c.2 (mem_Ici.mpr le_rfl) (mem_Ici.mpr hT.le) (show 0 ≤ 1 - t / T by rw [sub_nonneg, div_le_one hT]; exact h) (show 0 ≤ t / T by positivity) (by ring)
  simp only [smul_eq_mul, mul_zero, zero_add, sinh_zero, div_mul_cancel₀ _ hT.ne'] at this
  rw [div_mul_eq_mul_div, le_div_iff₀ hT] at this; linarith

lemma bend_eq {d H : ℝ} (hd : 0 < d) (hH : 0 < H) : bend d H = (d / (2 * sinh (H * d / 2))) ^ 2 := by
  have e : exp (H * d) = exp (H * d / 2) * exp (H * d / 2) := by rw [← exp_add]; congr 1; ring
  have p := exp_pos (H * d / 2)
  have s : 0 < sinh (H * d / 2) := sinh_pos_iff.mpr (by positivity)
  have s2 : exp (H * d) - 1 = 2 * sinh (H * d / 2) * exp (H * d / 2) := by
    rw [sinh_eq, e]
    have : exp (-(H * d / 2)) * exp (H * d / 2) = 1 := by rw [← exp_add]; simp
    linear_combination this
  unfold bend; rw [s2, e]; field_simp

/-- **A longer stretch has the larger variance**, and none more than the whole law. -/
lemma bend_falls {d D H : ℝ} (hd : 0 < d) (h : d ≤ D) (hH : 0 < H) : bend D H ≤ bend d H ∧ bend d H ≤ 1 / H ^ 2 ∧ 0 ≤ bend D H := by
  have hD : 0 < D := hd.trans_le h
  have s : ∀ {x : ℝ}, 0 < x → 0 < sinh (H * x / 2) := fun hx => sinh_pos_iff.mpr (by positivity)
  refine ⟨?_, ?_, ?_⟩
  · rw [bend_eq hd hH, bend_eq hD hH]
    have := s hd; have := s hD
    refine pow_le_pow_left₀ (by positivity) ?_ 2
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    have := sinh_line (show 0 < H * d / 2 by positivity) (show H * d / 2 ≤ H * D / 2 by gcongr)
    have k : H * (D * (2 * sinh (H * d / 2))) ≤ H * (d * (2 * sinh (H * D / 2))) := by linarith
    exact le_of_mul_le_mul_left k hH
  · rw [bend_eq hd hH, one_div, ← inv_pow, ← one_div]
    have := s hd
    refine pow_le_pow_left₀ (by positivity) ?_ 2
    rw [div_le_div_iff₀ (by positivity) hH]
    have := self_le_sinh_iff.mpr (show 0 ≤ H * d / 2 by positivity)
    linarith
  · unfold bend; positivity

/-- The log of the part of the law `exp (-H y)` that a stretch of the length `d` from the start has. -/
lemma derivs_part {d H : ℝ} (hd : 0 < d) (hH : 0 < H) :
    HasDerivAt (fun H => log (1 - exp (-(H * d)))) (d / (exp (H * d) - 1)) H ∧ HasDerivAt (fun H => d / (exp (H * d) - 1)) (-bend d H) H := by
  have p : 0 < exp (H * d) - 1 := by have := add_one_lt_exp (show H * d ≠ 0 by positivity); have : 0 < H * d := by positivity
                                     linarith
  have e : exp (-(H * d)) * exp (H * d) = 1 := by rw [← exp_add]; simp
  have q : 0 < 1 - exp (-(H * d)) := by rw [sub_pos, exp_lt_one_iff]; have : 0 < H * d := by positivity
                                        linarith
  have h1 : HasDerivAt (fun H => exp (H * d)) (exp (H * d) * d) H := by simpa using ((hasDerivAt_id H).mul_const d).exp
  constructor
  · have := (((((hasDerivAt_id H).mul_const d).neg).exp).const_sub 1).log q.ne'
    refine this.congr_deriv ?_
    simp only [Pi.neg_apply, id]
    rw [div_eq_div_iff q.ne' p.ne']; linear_combination d * e
  · have := (hasDerivAt_const H d).div (h1.sub_const 1) p.ne'
    refine this.congr_deriv ?_
    unfold bend; field_simp; ring

/-- **What a row adds is concave in the rate.** -/
lemma fallAdd_concave {row : LineRow} (h : Fair row) : ConcaveOn ℝ (Ioi 0) fun H => fallAdd H row := by
  by_cases hl : row.l = ⊥
  · have : (fun H => fallAdd H row) = fun _ => 0 := funext fun H => by rw [fallAdd, ite_eq_left hl]
    rw [this]; exact concaveOn_const 0 (convex_Ioi 0)
  obtain ⟨seen, l', r, n⟩ := row
  obtain ⟨l, rfl⟩ : ∃ l : ℝ, l' = l := ⟨l'.toReal, (EReal.coe_toReal (h.window.trans_le le_top).ne hl).symm⟩
  have hn : 0 < n := h.weight
  -- the log of the integral over a stretch
  have part : ∀ {p q H : ℝ}, 0 < H → p < q → log (fallChance H p q) = -(H * p) + log (1 - exp (-(H * (q - p)))) - log H := fun {p q H} hH hpq => by
    have e : fallChance H p q = exp (-(H * p)) * (1 - exp (-(H * (q - p)))) / H := by
      simp only [fallChance, fade_coe]; rw [mul_sub, mul_one, ← exp_add]; congr 3; ring
    have q0 : 0 < 1 - exp (-(H * (q - p))) := by rw [sub_pos, exp_lt_one_iff]; have := mul_pos hH (sub_pos.mpr hpq); linarith
    rw [e, log_div (by positivity) hH.ne', log_mul (exp_pos _).ne' q0.ne', log_exp]
  have tail : ∀ {p H : ℝ}, 0 < H → log (fallChance H p ⊤) = -(H * p) - log H := fun {p H} hH => by
    simp only [fallChance, fade_coe, fade_top, sub_zero]; rw [log_div (exp_pos _).ne' hH.ne', log_exp]
  have dlog : ∀ {H : ℝ}, 0 < H → HasDerivAt log (1 / H) H ∧ HasDerivAt (fun H : ℝ => 1 / H) (-(1 / H ^ 2)) H := fun {H} hH => by
    refine ⟨by simpa using hasDerivAt_log hH.ne', ?_⟩
    simpa [one_div] using hasDerivAt_inv hH.ne'
  have line : ∀ m H : ℝ, HasDerivAt (fun H => -(H * m)) (-m) H := fun m H => (((hasDerivAt_id H).mul_const m).neg).congr_deriv (by ring)
  cases seen with
  | «at» y =>
    have hly : l ≤ y := EReal.coe_le_coe_iff.mp h.first
    induction r with
    | bot => exact absurd h.window not_lt_bot
    | top =>
      have e : EqOn (fun H => n * (-(H * (y - l)) + log H)) (fun H => fallAdd H ⟨.at y, l, ⊤, n⟩) (Ioi 0) := fun H hH => by
        simp only [fallAdd, ite_eq_right hl, fallSeen]; rw [log_exp, tail hH]; ring
      refine ConcaveOn.congr ?_ e
      refine concaveOn_of_derivs (convex_Ioi 0) (f' := fun H => n * (-(y - l) + 1 / H)) (f'' := fun H => n * (0 + -(1 / H ^ 2))) fun H hH => ⟨((line _ H).add (dlog hH).1).const_mul n, ((hasDerivAt_const H _).add (dlog hH).2).const_mul n, ?_⟩
      have : 0 < 1 / H ^ 2 := by have : 0 < H := hH; positivity
      nlinarith
    | coe r =>
      have hlr : l < r := EReal.coe_lt_coe_iff.mp h.window
      have hd : 0 < r - l := sub_pos.mpr hlr
      have e : EqOn (fun H => n * (-(H * (y - l)) + log H - log (1 - exp (-(H * (r - l)))))) (fun H => fallAdd H ⟨.at y, l, r, n⟩) (Ioi 0) := fun H hH => by
        simp only [fallAdd, ite_eq_right hl, fallSeen]; rw [log_exp, part hH hlr]; ring
      refine ConcaveOn.congr ?_ e
      refine concaveOn_of_derivs (convex_Ioi 0) (f' := fun H => n * (-(y - l) + 1 / H - (r - l) / (exp (H * (r - l)) - 1))) (f'' := fun H => n * (0 + -(1 / H ^ 2) - -bend (r - l) H))
        fun H hH => ⟨(((line _ H).add (dlog hH).1).sub (derivs_part hd hH).1).const_mul n, (((hasDerivAt_const H _).add (dlog hH).2).sub (derivs_part hd hH).2).const_mul n, ?_⟩
      have := (bend_falls hd le_rfl hH).2.1
      nlinarith
  | within p' q' =>
    have hpq' := h.range p' q' rfl
    obtain ⟨p, rfl⟩ : ∃ p : ℝ, p' = p := ⟨p'.toReal, (EReal.coe_toReal (hpq'.trans_le le_top).ne ((EReal.bot_lt_coe l).trans_le h.first).ne').symm⟩
    have hqr : q' ≤ r := h.last
    have hlp : l ≤ p := EReal.coe_le_coe_iff.mp h.first
    induction q' with
    | bot => exact absurd hpq' not_lt_bot
    | top =>
      obtain rfl : r = ⊤ := top_le_iff.mp hqr
      have e : EqOn (fun H => n * -(H * (p - l))) (fun H => fallAdd H ⟨.within p ⊤, l, ⊤, n⟩) (Ioi 0) := fun H hH => by
        simp only [fallAdd, ite_eq_right hl, fallSeen]; rw [tail hH, tail hH]; ring
      refine ConcaveOn.congr ?_ e
      exact concaveOn_of_derivs (convex_Ioi 0) (f' := fun H => n * -(p - l)) (f'' := fun H => 0) fun H _ => ⟨(line _ H).const_mul n, hasDerivAt_const H _, le_rfl⟩
    | coe q =>
      have hpq : p < q := EReal.coe_lt_coe_iff.mp hpq'
      have hd : 0 < q - p := sub_pos.mpr hpq
      induction r with
      | bot => exact absurd (hpq'.trans_le hqr) not_lt_bot
      | top =>
        have e : EqOn (fun H => n * (-(H * (p - l)) + log (1 - exp (-(H * (q - p)))))) (fun H => fallAdd H ⟨.within p q, l, ⊤, n⟩) (Ioi 0) := fun H hH => by
          simp only [fallAdd, ite_eq_right hl, fallSeen]; rw [tail hH, part hH hpq]; ring
        refine ConcaveOn.congr ?_ e
        refine concaveOn_of_derivs (convex_Ioi 0) (f' := fun H => n * (-(p - l) + (q - p) / (exp (H * (q - p)) - 1))) (f'' := fun H => n * (0 + -bend (q - p) H))
          fun H hH => ⟨((line _ H).add (derivs_part hd hH).1).const_mul n, ((hasDerivAt_const H _).add (derivs_part hd hH).2).const_mul n, ?_⟩
        have := (bend_falls hd le_rfl hH).2.2
        nlinarith
      | coe r =>
        have hqr := EReal.coe_le_coe_iff.mp hqr
        have hlr : l < r := by linarith
        have hD : 0 < r - l := sub_pos.mpr hlr
        have e : EqOn (fun H => n * (-(H * (p - l)) + log (1 - exp (-(H * (q - p)))) - log (1 - exp (-(H * (r - l)))))) (fun H => fallAdd H ⟨.within p q, l, r, n⟩) (Ioi 0) := fun H hH => by
          simp only [fallAdd, ite_eq_right hl, fallSeen]; rw [part hH hlr, part hH hpq]; ring
        refine ConcaveOn.congr ?_ e
        refine concaveOn_of_derivs (convex_Ioi 0) (f' := fun H => n * (-(p - l) + (q - p) / (exp (H * (q - p)) - 1) - (r - l) / (exp (H * (r - l)) - 1))) (f'' := fun H => n * (0 + -bend (q - p) H - -bend (r - l) H))
          fun H hH => ⟨(((line _ H).add (derivs_part hd hH).1).sub (derivs_part hD hH).1).const_mul n, (((hasDerivAt_const H _).add (derivs_part hd hH).2).sub (derivs_part hD hH).2).const_mul n, ?_⟩
        have := (bend_falls (D := r - l) hd (by linarith) hH).1
        nlinarith

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

lemma concave_of_fair (hF : ∀ i, Fair (D i)) : ConcaveOn ℝ (Ioi 0) (fallValue D) := by
  classical
  have : ∀ s : Finset ι, ConcaveOn ℝ (Ioi 0) fun H => ∑ i ∈ s, fallAdd H (D i) := fun s => by
    induction s using Finset.induction_on with
    | empty => simpa using concaveOn_const (0 : ℝ) (convex_Ioi (0 : ℝ))
    | insert i s hi ih => simp only [Finset.sum_insert hi]; exact (fallAdd_concave (hF i)).add ih
  exact this Finset.univ

/-- **`X_+` and `X_-` are concave** in the rate: the section *The limits* of truncated.rst, for all rows. -/
theorem limits_concave (hD : ∀ i, (D i).Legal) : ConcaveOn ℝ (Ioi 0) (fallValue D) ∧ ConcaveOn ℝ (Ioi 0) (fallValue (mirror D)) :=
  ⟨concave_of_fair fun i => (hD i).fair, concave_of_fair fun i => (hD i).fair.flip⟩

end Surpyval.TruncatedFallConcave

#print axioms Surpyval.TruncatedFallConcave.limits_concave
