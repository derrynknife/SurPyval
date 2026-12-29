import SurpyvalProofs.LargerFamiliesMiddle
import SurpyvalProofs.LargerFamiliesTilt
import SurpyvalProofs.LargerFamiliesStirling

/-!
The log density of the GeneralizedGamma's `w` in `Q > 0` and `w` together, for Theorem 5 of larger_families.rst: its derivatives, and the most it
bends along a line on which `Q` moves by 1, which is Lemma 6's `c_w'' + λ⁴ g''(λ Q)` with `λ` the slope at that place.
-/

open Real Set
open Surpyval.LargerFamiliesTilt Surpyval.LargerFamiliesMiddle Surpyval.LargerFamiliesStirling

namespace Surpyval.LargerFamiliesNormalShape

/-- The log density of `w`. -/
noncomputable def fw (p : ℝ × ℝ) : ℝ := cw p.1 + (p.1 * p.2 + 1 - exp (p.1 * p.2)) / p.1 ^ 2

lemma fw_eq {Q : ℝ} (hQ : Q ≠ 0) (w : ℝ) : fw (Q, w) = log (Surpyval.LargerFamiliesGamma.ggamma 0 1 Q w) := by
  rw [log_ggamma hQ, fw]; ring

/-- Its slope in `w`, `λ`. -/
noncomputable def lam (Q w : ℝ) : ℝ := (1 - exp (Q * w)) / Q

/-- The second derivatives, `h_QQ`, `h_Qw` and `h_ww`. -/
noncomputable def fa (p : ℝ × ℝ) : ℝ := cw2 p.1 + (-(p.2 ^ 2 * exp (p.1 * p.2)) / p.1 ^ 2 - 4 * p.2 * (1 - exp (p.1 * p.2)) / p.1 ^ 3 +
  6 * (p.1 * p.2 + 1 - exp (p.1 * p.2)) / p.1 ^ 4)
noncomputable def fb (p : ℝ × ℝ) : ℝ := -(p.2 * exp (p.1 * p.2)) / p.1 - (1 - exp (p.1 * p.2)) / p.1 ^ 2
noncomputable def fc (p : ℝ × ℝ) : ℝ := -exp (p.1 * p.2)

lemma one_sub_lam {Q w : ℝ} (hQ : Q ≠ 0) : 1 - lam Q w * Q = exp (Q * w) := by rw [lam]; field_simp; ring

/-! ## The most it bends -/

/-- The bend of Lemma 6 in closed form. -/
lemma gee2_closed {Q w : ℝ} (hQ : 0 < Q) : lam Q w ^ 4 * gee2 (lam Q w * Q) = most fa fb fc (Q, w) - cw2 Q := by
  set l := lam Q w with hl
  have hE := one_sub_lam (w := w) hQ.ne'
  rw [← hl] at hE
  have hx : l * Q < 1 := by have := exp_pos (Q * w); linarith
  -- near `Q`, with the slope held
  have near : ∀ᶠ q in nhds Q, 0 < q ∧ l * q < 1 :=
    (lt_mem_nhds hQ).and ((show Continuous fun q => l * q by fun_prop).continuousAt.eventually_lt continuousAt_const hx)
  have d0 : ∀ q, 0 < q → l * q < 1 → HasDerivAt (fun q => 1 - l * q) (-l) q := fun q _ _ => by
    simpa using ((hasDerivAt_id q).const_mul l).const_sub 1
  -- the first derivative
  let G : ℝ → ℝ := fun q => (l * q * log (1 - l * q) - 2 * log (1 - l * q) - 2 * (l * q)) / q ^ 3
  have first : ∀ q, 0 < q → l * q < 1 → l ^ 3 * gee1 (l * q) = G q := by
    intro q hq hq1
    have h1 := (ggamma_tilted_bend hq1).1
    have e : (fun q => l ^ 2 * gee (l * q)) =ᶠ[nhds q] fun q => (l * q + (1 - l * q) * log (1 - l * q)) / q ^ 2 := by
      filter_upwards [lt_mem_nhds hq, (show Continuous fun q => l * q by fun_prop).continuousAt.eventually_lt continuousAt_const hq1]
        with u hu hu1
      rw [← gee_closed hu1]; field_simp
    have hp : 0 < 1 - l * q := by linarith
    have hid : HasDerivAt (fun q => l * q) l q := by simpa using (hasDerivAt_id q).const_mul l
    have h2 := ((hid.add ((d0 q hq hq1).mul ((d0 q hq hq1).log hp.ne'))).div (hasDerivAt_pow 2 q) (by positivity)).congr_of_eventuallyEq e
    rw [h1.unique h2]
    simp only [G, Pi.add_apply, Pi.mul_apply]; push_cast; field_simp; ring
  have h1 := (ggamma_tilted_bend hx).2.1
  have e : (fun q => l ^ 3 * gee1 (l * q)) =ᶠ[nhds Q] G := by
    filter_upwards [near] with q hq; exact first q hq.1 hq.2
  have hp : 0 < 1 - l * Q := by linarith
  have hid : HasDerivAt (fun q => l * q) l Q := by simpa using (hasDerivAt_id Q).const_mul l
  have hlog := (d0 Q hQ hx).log hp.ne'
  have h2 := ((((hid.mul hlog).sub (hlog.const_mul 2)).sub (hid.const_mul 2)).div (hasDerivAt_pow 3 Q) (by positivity)).congr_of_eventuallyEq e
  rw [h1.unique h2]
  have hE0 := exp_pos (Q * w)
  have hlogE : log (1 - l * Q) = Q * w := by rw [hE, log_exp]
  have hlQ : l * Q = 1 - exp (Q * w) := by linarith
  have hl' : l = (1 - exp (Q * w)) / Q := rfl
  simp only [Pi.sub_apply, Pi.mul_apply, most, fa, fb, fc, hE, log_exp]
  rw [hl']
  push_cast
  field_simp
  ring

/-- So it is at most `c_w'' + λ⁴ max(1, (1 - λ Q)^{-2}) / 6`. -/
lemma most_le {Q : ℝ} (hQ : 0 < Q) (w : ℝ) :
    most fa fb fc (Q, w) ≤ cw2 Q + 1 / 6 * (lam Q w ^ 4 * max 1 (1 / (1 - lam Q w * Q) ^ 2)) := by
  have hx : lam Q w * Q < 1 := by have := one_sub_lam (w := w) hQ.ne'; have := exp_pos (Q * w); linarith
  have h := mul_le_mul_of_nonneg_left (gee2_le hx) (show 0 ≤ lam Q w ^ 4 by positivity)
  rw [gee2_closed hQ] at h
  linarith

/-! ## Its derivatives along a line -/

lemma S2_cont : ContinuousOn S2 (Ioi 0) := by
  intro x hx
  have hx : 0 < x := hx
  have ha : 0 < x / 2 := by linarith
  have h1 : ∀ n : ℕ, ContinuousOn (fun y : ℝ => st2 (y + n)) (Ioi (x / 2)) := fun n => by
    have hd : ContinuousOn (fun y : ℝ => 2 * (y + n) ^ 2 * (y + n + 1) ^ 2) (Ioi (x / 2)) :=
      ((continuous_const.mul ((continuous_id.add continuous_const).pow 2)).mul
        (((continuous_id.add continuous_const).add continuous_const).pow 2)).continuousOn
    have h0 : ∀ y ∈ Ioi (x / 2), 2 * (y + n) ^ 2 * (y + n + 1) ^ 2 ≠ 0 := fun y hy => by
      have : 0 < y + n := shift_pos (ha.trans hy) n
      positivity
    have h1 : ContinuousOn (fun _ : ℝ => (1 : ℝ)) (Ioi (x / 2)) := continuousOn_const
    exact h1.div hd h0
  have h2 : Summable fun n : ℕ => 1 / 2 / (x / 2 + n) ^ 4 := sum_inv (a := x / 2) (c := 1 / 2) ha (p := 4) (by norm_num)
  have h3 : ∀ (n : ℕ) (y : ℝ), y ∈ Ioi (x / 2) → ‖st2 (y + n)‖ ≤ 1 / 2 / (x / 2 + n) ^ 4 := fun n y hy => by
    have hy : x / 2 < y := hy
    have h4 := shift_pos (ha.trans hy) n
    rw [Real.norm_of_nonneg (st2_nonneg _)]
    exact (st2_bound h4).trans (div_le_div_of_nonneg_left (by norm_num) (by positivity) (pow_le_pow_left₀ (by positivity) (by linarith) 4))
  have h : ContinuousOn (fun y => ∑' n : ℕ, st2 (y + n)) (Ioi (x / 2)) := continuousOn_tsum h1 h2 h3
  exact (h.continuousAt (Ioi_mem_nhds (show x / 2 < x by linarith))).continuousWithinAt

attribute [local irreducible] S1 S2

lemma cw2_cont : ContinuousOn cw2 (Ioi 0) := by
  have h : ContinuousOn (fun Q : ℝ => 1 / Q ^ 2) (Ioi 0) := by
    intro Q hQ; exact (hasDeriv_inv_sq (ne_of_gt hQ)).continuousAt.continuousWithinAt
  have hS1 : ContinuousOn S1 (Ioi 0) := fun x hx => (hasDeriv_S1 hx).continuousAt.continuousWithinAt
  have hS2 : ContinuousOn S2 (Ioi 0) := S2_cont
  have m : MapsTo (fun Q : ℝ => 1 / Q ^ 2) (Ioi 0) (Ioi 0) := fun Q hQ => by have : 0 < Q := hQ; show 0 < 1 / Q ^ 2; positivity
  have k4 : ContinuousOn (fun _ : ℝ => (-6 : ℝ)) (Ioi 0) := continuousOn_const
  have q4 : ContinuousOn (fun Q : ℝ => Q ^ 4) (Ioi 0) := by fun_prop
  have p4 : ContinuousOn (fun Q : ℝ => -6 / Q ^ 4) (Ioi 0) := k4.div q4 fun Q hQ => pow_ne_zero _ (ne_of_gt hQ)
  have k6 : ContinuousOn (fun _ : ℝ => (4 : ℝ)) (Ioi 0) := continuousOn_const
  have q6 : ContinuousOn (fun Q : ℝ => Q ^ 6) (Ioi 0) := by fun_prop
  have p6 : ContinuousOn (fun Q : ℝ => 4 / Q ^ 6) (Ioi 0) := k6.div q6 fun Q hQ => pow_ne_zero _ (ne_of_gt hQ)
  exact (p4.mul (hS1.comp h m)).sub (p6.mul (hS2.comp h m))

theorem fw_smooth : Smooth (Ioi 0) fw fa fb fc := by
  have fst0 : ∀ p ∈ Ioi (0 : ℝ) ×ˢ (univ : Set ℝ), p.1 ≠ 0 := fun p hp => ne_of_gt hp.1
  have c1 : ContinuousOn (fun p : ℝ × ℝ => p.1) (Ioi 0 ×ˢ univ) := continuousOn_fst
  have ce : Continuous fun p : ℝ × ℝ => exp (p.1 * p.2) := by fun_prop
  have pw : ∀ n : ℕ, ContinuousOn (fun p : ℝ × ℝ => p.1 ^ n) (Ioi (0 : ℝ) ×ˢ (univ : Set ℝ)) := fun n => by fun_prop
  have pn : ∀ n : ℕ, ∀ p ∈ Ioi (0 : ℝ) ×ˢ (univ : Set ℝ), p.1 ^ n ≠ 0 := fun n p hp => pow_ne_zero n (fst0 p hp)
  have of1 : ∀ {φ : ℝ → ℝ}, ContinuousOn φ (Ioi 0) → ContinuousOn (fun p : ℝ × ℝ => φ p.1) (Ioi 0 ×ˢ univ) := fun hφ =>
    hφ.comp continuousOn_fst fun p hp => hp.1
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · have hc : ContinuousOn cw (Ioi 0) := fun Q hQ => (hasDeriv_cw (ne_of_gt hQ)).continuousAt.continuousWithinAt
    have hn : ContinuousOn (fun p : ℝ × ℝ => p.1 * p.2 + 1 - exp (p.1 * p.2)) (Ioi (0 : ℝ) ×ˢ (univ : Set ℝ)) := by fun_prop
    exact (of1 hc).add (hn.div (pw 2) (pn 2))
  · intro Q t u v
    refine ⟨fun s => (cw1 (Q + s * u) + ((t + s * v) * (1 - exp ((Q + s * u) * (t + s * v))) / (Q + s * u) ^ 2 -
      2 * ((Q + s * u) * (t + s * v) + 1 - exp ((Q + s * u) * (t + s * v))) / (Q + s * u) ^ 3)) * u +
      (1 - exp ((Q + s * u) * (t + s * v))) / (Q + s * u) * v, fun s hs => ?_⟩
    have hq : Q + s * u ≠ 0 := ne_of_gt hs
    have d1 : HasDerivAt (fun s => Q + s * u) u s := by simpa using ((hasDerivAt_id s).mul_const u).const_add Q
    have d2 : HasDerivAt (fun s => t + s * v) v s := by simpa using ((hasDerivAt_id s).mul_const v).const_add t
    have dm := d1.mul d2
    have dE : HasDerivAt (fun s => exp ((Q + s * u) * (t + s * v))) (exp ((Q + s * u) * (t + s * v)) * (u * (t + s * v) + (Q + s * u) * v)) s := dm.exp
    have dN : HasDerivAt (fun s => (Q + s * u) * (t + s * v) + 1 - exp ((Q + s * u) * (t + s * v)))
        ((u * (t + s * v) + (Q + s * u) * v) - exp ((Q + s * u) * (t + s * v)) * (u * (t + s * v) + (Q + s * u) * v)) s := (dm.add_const 1).sub dE
    have d1E : HasDerivAt (fun s => 1 - exp ((Q + s * u) * (t + s * v))) (-(exp ((Q + s * u) * (t + s * v)) * (u * (t + s * v) + (Q + s * u) * v))) s :=
      dE.const_sub 1
    have p2 : HasDerivAt (fun s => (Q + s * u) ^ 2) (2 * (Q + s * u) * u) s := (d1.pow 2).congr_deriv (by push_cast; ring)
    have p3 : HasDerivAt (fun s => (Q + s * u) ^ 3) (3 * (Q + s * u) ^ 2 * u) s := (d1.pow 3).congr_deriv (by push_cast; ring)
    have c0 : HasDerivAt (fun s => cw (Q + s * u)) (cw1 (Q + s * u) * u) s := HasDerivAt.comp (h₂ := cw) s (hasDeriv_cw hq) d1
    have c1' : HasDerivAt (fun s => cw1 (Q + s * u)) (cw2 (Q + s * u) * u) s := HasDerivAt.comp (h₂ := cw1) s (hasDeriv_cw1 hq) d1
    constructor
    · refine (c0.add (dN.div p2 (pow_ne_zero 2 hq))).congr_deriv ?_
      field_simp; ring
    · have t1 := (d2.mul d1E).div p2 (pow_ne_zero 2 hq)
      have t2 := (dN.const_mul 2).div p3 (pow_ne_zero 3 hq)
      have t3 := (d1E.div d1 hq).mul_const v
      refine (((c1'.add (t1.sub t2)).mul_const u).add t3).congr_deriv ?_
      simp only [fa, fb, fc, Pi.mul_apply]
      field_simp; ring
  · have n1 : ContinuousOn (fun p : ℝ × ℝ => -(p.2 ^ 2 * exp (p.1 * p.2))) (Ioi (0 : ℝ) ×ˢ (univ : Set ℝ)) := by fun_prop
    have n2 : ContinuousOn (fun p : ℝ × ℝ => 4 * p.2 * (1 - exp (p.1 * p.2))) (Ioi (0 : ℝ) ×ˢ (univ : Set ℝ)) := by fun_prop
    have n3 : ContinuousOn (fun p : ℝ × ℝ => 6 * (p.1 * p.2 + 1 - exp (p.1 * p.2))) (Ioi (0 : ℝ) ×ˢ (univ : Set ℝ)) := by fun_prop
    exact (of1 cw2_cont).add (((n1.div (pw 2) (pn 2)).sub (n2.div (pw 3) (pn 3))).add (n3.div (pw 4) (pn 4)))
  · have n1 : ContinuousOn (fun p : ℝ × ℝ => -(p.2 * exp (p.1 * p.2))) (Ioi (0 : ℝ) ×ˢ (univ : Set ℝ)) := by fun_prop
    have n2 : ContinuousOn (fun p : ℝ × ℝ => 1 - exp (p.1 * p.2)) (Ioi (0 : ℝ) ×ˢ (univ : Set ℝ)) := by fun_prop
    exact (n1.div c1 fst0).sub (n2.div (pw 2) (pn 2))
  · exact ce.neg.continuousOn
  · exact fun p _ => neg_neg_of_pos (exp_pos _)

end Surpyval.LargerFamiliesNormalShape

#print axioms Surpyval.LargerFamiliesNormalShape.fw_smooth
