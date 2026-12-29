import SurpyvalProofs.FrailtyTrapezoid
import SurpyvalProofs.SemiparametricMeans

/-!
# Cox's likelihood with exact ties: the integral behind it

**Theorem 10** of `docs/proofs/semiparametric.rst`. With `d` tied failures, of the scores `c j` as shares of the total of the others at risk, the likelihood is the integral `L` of `tied c`, and its slope is made of the means `q j / L`, with `q j` the integral of `tiedBy c j`. The code takes them by the trapezoid rule.

* `ties_rule`: **Theorem 10**, over the whole line, with any first point; `tiedBy_eq`: `tiedBy` is the page's `f_j`;
* `ties_ends`: what the rule leaves out beyond an end (*The ends*);
* `ties_together`, `ties_means`: both errors together, and the error of the means (*The slope*).
-/

open MeasureTheory Real Set Filter Topology
open Complex (I)

namespace Surpyval.SemiparametricExactTies

open FrailtyTrapezoid

variable {d : ℕ} {c : Fin d → ℝ}

/-- The page's `f`. -/
noncomputable def tied (c : Fin d → ℝ) (u : ℝ) : ℝ := rexp (u - rexp u) * ∏ j, (1 - rexp (-(c j * rexp u)))

/-- The page's `f_j`, with the singular point of the page's formula cancelled. -/
noncomputable def tiedBy (c : Fin d → ℝ) (j : Fin d) (u : ℝ) : ℝ :=
  rexp (u - rexp u) * ∏ k, if k = j then c k * rexp u * rexp (-(c k * rexp u)) else 1 - rexp (-(c k * rexp u))

/-- `f_j` as the page writes it. -/
lemma tiedBy_eq (hc : ∀ j, 0 < c j) (j : Fin d) (u : ℝ) : tiedBy c j u = tied c u * (c j * rexp u / (rexp (c j * rexp u) - 1)) := by
  have x0 : 0 < c j * rexp u := mul_pos (hc j) (Real.exp_pos u)
  have h1 : 0 < rexp (c j * rexp u) - 1 := by linarith [Real.add_one_lt_exp x0.ne']
  unfold tiedBy tied
  rw [mul_assoc]; congr 1
  rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ j), ← Finset.mul_prod_erase _ (fun k => 1 - rexp (-(c k * rexp u))) (Finset.mem_univ j), ite_eq_left rfl,
    Finset.prod_congr rfl fun k hk => ite_eq_right (Finset.ne_of_mem_erase hk)]
  have h2 : c j * rexp u * rexp (-(c j * rexp u)) = (1 - rexp (-(c j * rexp u))) * (c j * rexp u / (rexp (c j * rexp u) - 1)) := by
    rw [Real.exp_neg]; field_simp
  rw [h2]; ring

/-! ## Off the line -/

/-- The factor of one failure, for complex ages: of its chance (`b = false`) or of its slope. -/
noncomputable def part (b : Bool) (w : ℂ) : ℂ := if b then w * Complex.exp (-w) else 1 - Complex.exp (-w)

/-- `f` and all `f_j` at once, for complex `u`. -/
noncomputable def full (c : Fin d → ℝ) (s : Fin d → Bool) (z : ℂ) : ℂ := Complex.exp (z - Complex.exp z) * ∏ j, part (s j) (c j * Complex.exp z)

noncomputable def realPart (b : Bool) (x : ℝ) : ℝ := if b then x * rexp (-x) else 1 - rexp (-x)

noncomputable def fullReal (c : Fin d → ℝ) (s : Fin d → Bool) (u : ℝ) : ℝ := rexp (u - rexp u) * ∏ j, realPart (s j) (c j * rexp u)

lemma full_real (c : Fin d → ℝ) (s : Fin d → Bool) (u : ℝ) : full c s u = (fullReal c s u : ℂ) := by
  unfold full fullReal part realPart
  push_cast
  congr 1
  refine Finset.prod_congr rfl fun j _ => ?_
  split_ifs <;> push_cast <;> rfl

lemma full_diff (c : Fin d → ℝ) (s : Fin d → Bool) : Differentiable ℂ (full c s) := by
  unfold full
  refine Differentiable.mul (by fun_prop) (Differentiable.fun_finsetProd fun j _ => ?_)
  unfold part; split_ifs <;> fun_prop

/-- *`|1 - e^(-w)|` and `|w e^(-w)|`*, for `w` at the angle `a` or less. -/
lemma part_le {w : ℂ} {κ : ℝ} (hκ : 0 < κ) (b : Bool) (hw : ‖w‖ * κ = w.re) : ‖part b w‖ ≤ realPart b (‖w‖ * κ) / κ := by
  unfold part realPart
  split_ifs
  · rw [norm_mul, Complex.norm_exp, Complex.neg_re, ← hw]
    exact le_of_eq (by field_simp)
  · rcases eq_or_ne w 0 with h0 | h0
    · subst h0; simp
    have n0 : 0 < ‖w‖ := norm_pos_iff.2 h0
    have e : (1 : ℂ) - Complex.exp (-w) = ∫ s : ℝ in (0:ℝ)..1, w * Complex.exp (-w * s) := by
      rw [intervalIntegral.integral_const_mul, integral_exp_mul_complex (neg_ne_zero.2 h0)]
      simp; field_simp; ring
    have e2 : ∫ s : ℝ in (0:ℝ)..1, ‖w‖ * rexp (-(‖w‖ * κ) * s) = (1 - rexp (-(‖w‖ * κ))) / κ := by
      have hne : -(‖w‖ * κ) ≠ 0 := neg_ne_zero.2 (mul_pos n0 hκ).ne'
      rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_comp_mul_left (fun x => rexp x) hne, integral_exp]
      simp; field_simp; ring
    rw [e, ← e2]
    refine (intervalIntegral.norm_integral_le_integral_norm zero_le_one).trans (le_of_eq (intervalIntegral.integral_congr fun s _ => ?_))
    simp only [norm_mul, Complex.norm_exp]
    congr 2; rw [hw]; simp

lemma realPart_nonneg (b : Bool) {x : ℝ} (hx : 0 ≤ x) : 0 ≤ realPart b x := by
  unfold realPart; split_ifs
  · exact mul_nonneg hx (Real.exp_pos _).le
  · linarith [Real.exp_le_one_iff.2 (neg_nonpos.2 hx)]

/-- *`x e^(-x) ≤ 1 - e^(-x)`*: `q j` is at most `L`. -/
lemma realPart_le (b : Bool) {x : ℝ} : realPart b x ≤ realPart false x := by
  have : x * rexp (-x) ≤ 1 - rexp (-x) := by
    have h := Real.add_one_le_exp x
    have h2 : rexp x * rexp (-x) = 1 := by rw [← Real.exp_add]; simp
    nlinarith [Real.exp_pos (-x)]
  unfold realPart; cases b <;> simp [this]

lemma fullReal_nonneg (hc : ∀ j, 0 < c j) (s : Fin d → Bool) (u : ℝ) : 0 ≤ fullReal c s u :=
  mul_nonneg (Real.exp_pos _).le (Finset.prod_nonneg fun j _ => realPart_nonneg _ (mul_pos (hc j) (Real.exp_pos u)).le)

lemma fullReal_le (hc : ∀ j, 0 < c j) (s : Fin d → Bool) (u : ℝ) : fullReal c s u ≤ tied c u :=
  mul_le_mul_of_nonneg_left (Finset.prod_le_prod₀ (fun j _ => realPart_nonneg _ (mul_pos (hc j) (Real.exp_pos u)).le) fun j _ => realPart_le (s j)) (Real.exp_pos _).le

/-- At the edge of the strip `f` is at most `(cos α)^-(d + 1)` times its value at `v = u + log (cos α)`. -/
lemma edge_le (hc : ∀ j, 0 < c j) (s : Fin d → Bool) {z : ℂ} (hz : 0 < Real.cos z.im) : ‖full c s z‖ ≤ (Real.cos z.im)⁻¹ ^ (d + 1) * fullReal c s (z.re + Real.log (Real.cos z.im)) := by
  set κ := Real.cos z.im
  have ev : rexp (z.re + Real.log κ) = rexp z.re * κ := by rw [Real.exp_add, Real.exp_log hz]
  have first : ‖Complex.exp (z - Complex.exp z)‖ = κ⁻¹ * rexp (z.re + Real.log κ - rexp (z.re + Real.log κ)) := by
    rw [Complex.norm_exp, Real.exp_sub (z.re + Real.log κ), ev, Complex.sub_re, Complex.exp_re, Real.exp_sub]; field_simp; rfl
  have each : ∀ j, ‖part (s j) (c j * Complex.exp z)‖ ≤ κ⁻¹ * realPart (s j) (c j * rexp (z.re + Real.log κ)) := fun j => by
    have n : ‖(c j : ℂ) * Complex.exp z‖ = c j * rexp z.re := by rw [norm_mul, Complex.norm_exp, Complex.norm_real, Real.norm_of_nonneg (hc j).le]
    have := part_le (w := c j * Complex.exp z) hz (s j) (by rw [n, Complex.re_ofReal_mul, Complex.exp_re]; ring)
    rw [n] at this
    rw [ev, ← mul_assoc]; exact this.trans_eq (by rw [div_eq_inv_mul])
  unfold full fullReal
  rw [norm_mul, first, norm_prod]
  calc _ ≤ κ⁻¹ * rexp (z.re + Real.log κ - rexp (z.re + Real.log κ)) * ∏ j, κ⁻¹ * realPart (s j) (c j * rexp (z.re + Real.log κ)) :=
        mul_le_mul_of_nonneg_left (Finset.prod_le_prod₀ (fun j _ => norm_nonneg _) fun j _ => each j) (mul_nonneg (inv_nonneg.2 hz.le) (Real.exp_pos _).le)
    _ = _ := by rw [Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ, Fintype.card_fin, pow_succ]; ring

/-- `f` goes to 0 at both ends of the line, exponentially. -/
lemma tied_small (hc : ∀ j, 0 < c j) (u : ℝ) : tied c u ≤ 2 * rexp (-|u|) := by
  have p1 : ∏ j, (1 - rexp (-(c j * rexp u))) ≤ 1 := Finset.prod_le_one₀ (fun j _ => realPart_nonneg false (mul_pos (hc j) (Real.exp_pos u)).le) fun j _ => by linarith [Real.exp_pos (-(c j * rexp u))]
  refine (mul_le_of_le_one_right (Real.exp_pos _).le p1).trans ?_
  have e2 : (2 : ℝ) = rexp (Real.log 2) := (Real.exp_log two_pos).symm
  rcases le_total 0 u with h | h
  · have q := Real.quadratic_le_exp_of_nonneg (Real.exp_pos u).le
    rw [abs_of_nonneg h, Real.exp_sub, Real.exp_neg]
    rw [div_le_iff₀ (Real.exp_pos _), mul_comm (2 : ℝ), mul_assoc, ← div_eq_inv_mul, le_div_iff₀ (Real.exp_pos _)]
    nlinarith [Real.exp_pos u]
  · rw [abs_of_nonpos h, neg_neg]
    have : rexp (u - rexp u) ≤ rexp u := Real.exp_le_exp.2 (by linarith [Real.exp_pos u])
    linarith [Real.exp_pos u]

lemma full_falls (hc : ∀ j, 0 < c j) (s : Fin d → Bool) {a : ℝ} (ha : a < π / 2) (ha0 : 0 ≤ a) : FallsOff (full c s) a := by
  have k0 : 0 < Real.cos a := Real.cos_pos_of_mem_Ioo ⟨by linarith, ha⟩
  refine ⟨(Real.cos a)⁻¹ ^ (d + 1) * (2 * rexp |Real.log (Real.cos a)|), 1, one_pos, fun z hz => ?_⟩
  have k1 : Real.cos a ≤ Real.cos z.im := by
    rw [← Real.cos_abs z.im]; exact Real.cos_le_cos_of_nonneg_of_le_pi (abs_nonneg _) (by linarith [Real.pi_pos]) hz
  have kz := k0.trans_le k1
  refine (edge_le hc s kz).trans ?_
  have l1 : |Real.log (Real.cos z.im)| ≤ |Real.log (Real.cos a)| := by
    have a1 := Real.log_nonpos k0.le (Real.cos_le_one a)
    have a2 := Real.log_nonpos kz.le (Real.cos_le_one z.im)
    rw [abs_of_nonpos a1, abs_of_nonpos a2]; linarith [Real.log_le_log k0 k1]
  have t1 : fullReal c s (z.re + Real.log (Real.cos z.im)) ≤ 2 * rexp |Real.log (Real.cos a)| * rexp (-(1 * |z.re|)) := by
    refine ((fullReal_le hc s _).trans (tied_small hc _)).trans ?_
    rw [mul_assoc, ← Real.exp_add]
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) two_pos.le
    have := abs_sub_abs_le_abs_sub z.re (-Real.log (Real.cos z.im))
    rw [abs_neg, sub_neg_eq_add] at this; linarith
  rw [mul_assoc ((Real.cos a)⁻¹ ^ (d + 1))]
  exact mul_le_mul (pow_le_pow_left₀ (inv_nonneg.2 kz.le) (inv_anti₀ k0 k1) _) t1 (fullReal_nonneg hc s _) (pow_nonneg (inv_nonneg.2 k0.le) _)

lemma fullReal_integrable (hc : ∀ j, 0 < c j) (s : Fin d → Bool) : Integrable (fullReal c s) := by
  have cont : Continuous (fullReal c s) := by
    have h1 : Continuous fun u : ℝ => rexp (u - rexp u) := by fun_prop
    have h2 : Continuous fun u : ℝ => ∏ j, realPart (s j) (c j * rexp u) := by
      refine continuous_finsetProd _ fun j _ => ?_
      unfold realPart; split_ifs <;> fun_prop
    exact h1.mul h2
  refine ((integrable_exp_abs one_pos).const_mul 2).mono' cont.aestronglyMeasurable (ae_of_all _ fun u => ?_)
  rw [Real.norm_of_nonneg (fullReal_nonneg hc s u), one_mul]; exact (fullReal_le hc s u).trans (tied_small hc u)

/-! ## The rule -/

/-- The page's `ε`. -/
noncomputable def eps (d : ℕ) (a h : ℝ) : ℝ := 2 * (Real.cos a)⁻¹ ^ (d + 1) / (rexp (2 * π * a / h) - 1)

/-- `full` with any first point. -/
noncomputable def from₀ (c : Fin d → ℝ) (s : Fin d → Bool) (u₀ : ℝ) (z : ℂ) : ℂ := full c s (z + u₀)

lemma from_real (c : Fin d → ℝ) (s : Fin d → Bool) (u₀ x : ℝ) : from₀ c s u₀ x = (fullReal c s (x + u₀) : ℂ) := by
  rw [← full_real, from₀, Complex.ofReal_add]

lemma from_falls (hc : ∀ j, 0 < c j) (s : Fin d → Bool) (u₀ : ℝ) {a : ℝ} (ha : a < π / 2) (ha0 : 0 ≤ a) : FallsOff (from₀ c s u₀) a := by
  obtain ⟨A, q, hq, H⟩ := full_falls hc s ha ha0
  refine ⟨|A| * rexp (q * |u₀|), q, hq, fun z hz => ?_⟩
  refine (H (z + u₀) (by simpa using hz)).trans ?_
  rw [mul_assoc, ← Real.exp_add]
  refine mul_le_mul (le_abs_self A) (Real.exp_le_exp.2 ?_) (Real.exp_pos _).le (abs_nonneg _)
  have := abs_sub_abs_le_abs_sub z.re (-u₀)
  rw [abs_neg, sub_neg_eq_add] at this
  have e : ((z + u₀ : ℂ)).re = z.re + u₀ := by simp
  rw [e]
  have := mul_le_mul_of_nonneg_left this hq.le
  rw [mul_sub] at this; linarith

/-- *So `N ≤ (cos α)^-(d + 1) L`.* -/
lemma from_edge (hc : ∀ j, 0 < c j) (s : Fin d → Bool) (u₀ : ℝ) {b : ℝ} (k0 : 0 < Real.cos b) : ∫ x : ℝ, ‖from₀ c s u₀ (x + b * I)‖ ≤ (Real.cos b)⁻¹ ^ (d + 1) * ∫ u, tied c u := by
  have i1 := ((fullReal_integrable hc s).comp_add_right (u₀ + Real.log (Real.cos b))).const_mul ((Real.cos b)⁻¹ ^ (d + 1))
  have i2 : ∫ x, (Real.cos b)⁻¹ ^ (d + 1) * fullReal c s (x + (u₀ + Real.log (Real.cos b))) = (Real.cos b)⁻¹ ^ (d + 1) * ∫ u, fullReal c s u := by
    rw [integral_const_mul, integral_add_right_eq_self (fun u => fullReal c s u)]
  have i3 : ∫ u, fullReal c s u ≤ ∫ u, tied c u := integral_mono (fullReal_integrable hc s) (fullReal_integrable hc fun _ => false) fun u => fullReal_le hc s u
  refine (integral_mono_of_nonneg (ae_of_all _ fun x => norm_nonneg _) i1 (ae_of_all _ fun x => ?_)).trans (i2.le.trans (mul_le_mul_of_nonneg_left i3 (pow_nonneg (inv_nonneg.2 k0.le) _)))
  have im : ((x : ℂ) + b * I + u₀).im = b := by simp
  have re : ((x : ℂ) + b * I + u₀).re = x + u₀ := by simp
  have := edge_le hc s (z := (x : ℂ) + b * I + u₀) (by rw [im]; exact k0)
  rw [im, re, add_assoc (x : ℝ)] at this; exact this

lemma rule (hc : ∀ j, 0 < c j) (s : Fin d → Bool) {a h : ℝ} (ha : 0 < a) (ha2 : a < π / 2) (hh : 0 < h) (u₀ : ℝ) :
    (Summable fun k : ℤ => fullReal c s (u₀ + k * h)) ∧ |h * ∑' k : ℤ, fullReal c s (u₀ + k * h) - ∫ u, fullReal c s u| ≤ eps d a h * ∫ u, tied c u := by
  have k0 : 0 < Real.cos a := Real.cos_pos_of_mem_Ioo ⟨by linarith, ha2⟩
  have low : ∫ x : ℝ, ‖from₀ c s u₀ (x - a * I)‖ ≤ (Real.cos a)⁻¹ ^ (d + 1) * ∫ u, tied c u := by
    have := from_edge hc s u₀ (b := -a) (by rw [Real.cos_neg]; exact k0)
    rw [Real.cos_neg] at this
    have e : ∀ x : ℝ, (x : ℂ) + ((-a : ℝ) : ℂ) * I = x - a * I := fun x => by rw [Complex.ofReal_neg]; ring
    simp only [e] at this; exact this
  have dif : Differentiable ℂ (from₀ c s u₀) := (full_diff c s).comp (differentiable_id.add_const _)
  have T := trapezoid_error ha hh dif.differentiableOn (from_falls hc s u₀ ha2 ha.le) (from_edge hc s u₀ k0) low
  have pts : ∀ k : ℤ, from₀ c s u₀ (k * h) = (fullReal c s (u₀ + k * h) : ℂ) := fun k => by
    have := from_real c s u₀ (k * h)
    rw [add_comm (k * h : ℝ)] at this
    rw [← this]; congr 1; push_cast; ring
  have int : ∫ x : ℝ, from₀ c s u₀ x = ((∫ u, fullReal c s u : ℝ) : ℂ) := by
    simp only [from_real]
    rw [integral_complex_ofReal, integral_add_right_eq_self (fun u => fullReal c s u)]
  simp only [pts, int] at T
  refine ⟨Complex.summable_ofReal.1 T.1, ?_⟩
  have e : (h : ℂ) * ∑' k : ℤ, (fullReal c s (u₀ + k * h) : ℂ) - ((∫ u, fullReal c s u : ℝ) : ℂ) = ((h * ∑' k : ℤ, fullReal c s (u₀ + k * h) - ∫ u, fullReal c s u : ℝ) : ℂ) := by
    rw [Complex.ofReal_sub, Complex.ofReal_mul, Complex.ofReal_tsum]
  have T2 := T.2
  rw [e, Complex.norm_real, Real.norm_eq_abs] at T2
  exact T2.trans_eq (by unfold eps; ring)

/-- **Theorem 10** of semiparametric.rst. Over the whole line the trapezoid rule with the step `h` gives the likelihood `L` of `d` tied failures and each `q j` with an error of at most `ε L`, for every `α` between 0 and `π / 2`, with `ε = 2 (cos α)^-(d + 1) / (exp (2 π α / h) - 1)`. -/
theorem ties_rule (hc : ∀ j, 0 < c j) {a h : ℝ} (ha : 0 < a) (ha2 : a < π / 2) (hh : 0 < h) (u₀ : ℝ) :
    |h * ∑' k : ℤ, tied c (u₀ + k * h) - ∫ u, tied c u| ≤ eps d a h * ∫ u, tied c u ∧
    ∀ j, |h * ∑' k : ℤ, tiedBy c j (u₀ + k * h) - ∫ u, tiedBy c j u| ≤ eps d a h * ∫ u, tied c u := by
  refine ⟨(rule hc (fun _ => false) ha ha2 hh u₀).2, fun j => ?_⟩
  have e : ∀ u, tiedBy c j u = fullReal c (fun k => decide (k = j)) u := fun u => by
    unfold tiedBy fullReal realPart; congr 1
    exact Finset.prod_congr rfl fun k _ => by by_cases h : k = j <;> simp [h]
  simp only [e]; exact (rule hc _ ha ha2 hh u₀).2

/-- *As `q j ≤ L`*, and `q j ≥ 0`. -/
theorem slope_mem (hc : ∀ j, 0 < c j) (j : Fin d) : 0 ≤ ∫ u, tiedBy c j u ∧ ∫ u, tiedBy c j u ≤ ∫ u, tied c u := by
  have e : tiedBy c j = fullReal c (fun k => decide (k = j)) := funext fun u => by
    unfold tiedBy fullReal realPart; congr 1
    exact Finset.prod_congr rfl fun k _ => by by_cases h : k = j <;> simp [h]
  rw [e]
  exact ⟨integral_nonneg fun u => fullReal_nonneg hc _ u, integral_mono (fullReal_integrable hc _) (fullReal_integrable hc fun _ => false) fun u => fullReal_le hc _ u⟩

/-! ## The ends, and the slope -/

lemma tied_pos (hc : ∀ j, 0 < c j) (u : ℝ) : 0 < tied c u :=
  mul_pos (Real.exp_pos _) (Finset.prod_pos fun j _ => sub_pos.2 (by rw [← Real.exp_zero]; exact Real.exp_lt_exp.2 (neg_lt_zero.2 (mul_pos (hc j) (Real.exp_pos u)))))

/-- *`log f` is concave.* -/
theorem log_tied_concave (hc : ∀ j, 0 < c j) : ConcaveOn ℝ univ fun u => Real.log (tied c u) := by
  have e : (fun u => Real.log (tied c u)) = fun u => (u - rexp u) + ∑ j, Real.log (1 - rexp (-rexp (u + Real.log (c j)))) := funext fun u => by
    have h : ∀ j, rexp (u + Real.log (c j)) = c j * rexp u := fun j => by rw [Real.exp_add, Real.exp_log (hc j), mul_comm]
    have p : ∀ j ∈ Finset.univ, 1 - rexp (-(c j * rexp u)) ≠ 0 := fun j _ => (sub_pos.2 (by rw [← Real.exp_zero]; exact Real.exp_lt_exp.2 (neg_lt_zero.2 (mul_pos (hc j) (Real.exp_pos u))))).ne'
    unfold tied
    rw [Real.log_mul (Real.exp_pos _).ne' (Finset.prod_ne_zero_iff.2 p), Real.log_exp, Real.log_prod p]
    simp only [h]
  rw [e]
  refine ConcaveOn.add ((concaveOn_id convex_univ).sub convexOn_exp) ?_
  have : ConcaveOn ℝ univ (∑ j : Fin d, fun u => Real.log (1 - rexp (-rexp (u + Real.log (c j))))) := by
    refine Finset.sum_induction _ (fun g : ℝ → ℝ => ConcaveOn ℝ univ g) (fun _ _ => ConcaveOn.add) (concaveOn_const 0 convex_univ) fun j _ => ?_
    have := (GeneralLogConcave.sev_law.log_below_concave).comp_affineMap (AffineMap.lineMap (Real.log (c j)) (Real.log (c j) + 1))
    simp only [preimage_univ] at this
    refine this.congr fun u _ => ?_
    simp only [Function.comp, AffineMap.lineMap_apply, vsub_eq_sub, vadd_eq_add, smul_eq_mul]; congr 5; ring
  refine this.congr fun u _ => ?_
  simp

/-- *The ends.* Let `f` be `e^(-s)` times its value `F` at `u`, at one end, a distance `B` from there. What the rule leaves out beyond that end is at most `F e^(-s) B / s`. (`σ` is 1 for the upper end and -1 for the lower.) -/
theorem ties_ends (hc : ∀ j, 0 < c j) {h u B s σ : ℝ} (hh : 0 < h) (hB : 0 < B) (hs : 0 < s) (e : tied c (u + σ * B) = rexp (-s) * tied c u) :
    (Summable fun k : ℕ => h * tied c (u + σ * (B + (k + 1) * h))) ∧ ∑' k : ℕ, h * tied c (u + σ * (B + (k + 1) * h)) ≤ tied c u * rexp (-s) * B / s := by
  set F := tied c u
  have F0 : 0 < F := tied_pos hc u
  set r := rexp (-(h * s / B))
  have hx : 0 < h * s / B := by positivity
  have r0 : 0 < r := Real.exp_pos _
  have r1 : r < 1 := by rw [← Real.exp_zero]; exact Real.exp_lt_exp.2 (neg_lt_zero.2 hx)
  -- beyond the end `log f` falls by at least `s / B` a unit
  have key : ∀ x, 0 ≤ x → tied c (u + σ * (B + x)) ≤ F * rexp (-s) * rexp (-(x * s / B)) := fun x hx => by
    have hBx : 0 < B + x := by linarith
    have cc := (log_tied_concave hc).2 (mem_univ u) (mem_univ (u + σ * (B + x))) (show 0 ≤ x / (B + x) by positivity) (show 0 ≤ B / (B + x) by positivity) (by field_simp; ring)
    have pt : (x / (B + x)) • u + (B / (B + x)) • (u + σ * (B + x)) = u + σ * B := by simp only [smul_eq_mul]; field_simp; ring
    simp only at cc
    rw [pt, e, Real.log_mul (Real.exp_pos _).ne' F0.ne', Real.log_exp, smul_eq_mul, smul_eq_mul] at cc
    have cc2 : B * Real.log (tied c (u + σ * (B + x))) ≤ B * (Real.log F - s - x * s / B) := by
      have := mul_le_mul_of_nonneg_left cc hBx.le
      have e1 : (B + x) * (x / (B + x) * Real.log F + B / (B + x) * Real.log (tied c (u + σ * (B + x)))) = x * Real.log F + B * Real.log (tied c (u + σ * (B + x))) := by field_simp
      rw [e1] at this
      have e2 : B * (Real.log F - s - x * s / B) = B * Real.log F - B * s - x * s := by field_simp
      rw [e2]; linarith
    have := le_of_mul_le_mul_left cc2 hB
    rw [Real.log_le_iff_le_exp (tied_pos hc _)] at this
    refine this.trans_eq ?_
    rw [show Real.log F - s - x * s / B = Real.log F + -s + -(x * s / B) by ring, Real.exp_add, Real.exp_add, Real.exp_log F0]
  have term : ∀ k : ℕ, h * tied c (u + σ * (B + (k + 1) * h)) ≤ h * (F * rexp (-s)) * r * r ^ k := fun k => by
    have := mul_le_mul_of_nonneg_left (key ((k + 1) * h) (by positivity)) hh.le
    refine this.trans_eq ?_
    rw [mul_assoc (h * (F * rexp (-s))), ← pow_succ', ← Real.exp_natCast_mul]
    rw [show ((k + 1 : ℕ) : ℝ) * -(h * s / B) = -((k + 1) * h * s / B) by push_cast; ring]; ring
  have geo : HasSum (fun k : ℕ => h * (F * rexp (-s)) * r * r ^ k) (h * (F * rexp (-s)) * r * (1 - r)⁻¹) := (hasSum_geometric_of_lt_one r0.le r1).mul_left _
  have sm : Summable fun k : ℕ => h * tied c (u + σ * (B + (k + 1) * h)) := Summable.of_nonneg_of_le (fun k => mul_nonneg hh.le (tied_pos hc _).le) term geo.summable
  refine ⟨sm, (sm.tsum_le_tsum term geo.summable).trans ?_⟩
  rw [geo.tsum_eq]
  -- `r / (1 - r) ≤ B / (h s)`
  have q : r * (h * s / B) ≤ 1 - r := by
    have h1 := Real.add_one_le_exp (h * s / B)
    have h2 : rexp (h * s / B) * r = 1 := by rw [← Real.exp_add]; simp
    nlinarith
  have q2 : r * (1 - r)⁻¹ ≤ B / (h * s) := by
    rw [← div_eq_mul_inv, div_le_div_iff₀ (by linarith) (by positivity)]
    have := mul_le_mul_of_nonneg_left q hB.le
    have e3 : B * (r * (h * s / B)) = r * (h * s) := by field_simp
    linarith
  calc h * (F * rexp (-s)) * r * (1 - r)⁻¹ = h * (F * rexp (-s)) * (r * (1 - r)⁻¹) := by ring
    _ ≤ h * (F * rexp (-s)) * (B / (h * s)) := mul_le_mul_of_nonneg_left q2 (by positivity)
    _ = _ := by field_simp

/-- The rule and the ends together. `R` is what the rule gives over the whole line for a number `q` between 0 and `L`, `T` what it gives at the points taken, and `S` the sum taken for `L`, which is no more than the whole one. If the ends leave out at most the share `τ` of `S`, `T` is within `ε' L` of `q`, `ε' = ε + τ (1 + ε)`. -/
theorem ties_together {L q R R' T S ε τ : ℝ} (hτ : 0 ≤ τ) (h1 : |R - q| ≤ ε * L) (h2 : |R' - L| ≤ ε * L) (hS : S ≤ R') (hT : T ≤ R) (he : R - T ≤ τ * S) : |T - q| ≤ (ε + τ * (1 + ε)) * L := by
  have a := abs_le.1 h1
  have b := abs_le.1 h2
  have : τ * S ≤ τ * ((1 + ε) * L) := mul_le_mul_of_nonneg_left (by linarith) hτ
  have t0 : 0 ≤ τ * ((1 + ε) * L) := by
    have : 0 ≤ R - T := by linarith
    linarith
  exact abs_le.2 ⟨by nlinarith, by nlinarith⟩

/-- *The slope.* If `L` and `q` are off by at most `ε' L`, with `ε' < 1`, the mean `q / L` is off by at most `2 ε' / (1 - ε')`. -/
theorem ties_means {L q L' q' ε : ℝ} (hL : 0 < L) (hq : 0 ≤ q) (hqL : q ≤ L) (he : ε < 1) (h1 : |L' - L| ≤ ε * L) (h2 : |q' - q| ≤ ε * L) : 0 < L' ∧ |q' / L' - q / L| ≤ 2 * ε / (1 - ε) := by
  have a := abs_le.1 h1
  have b := abs_le.1 h2
  have L0 : 0 < L' := by nlinarith
  have e0 : 0 ≤ ε := by have := (abs_nonneg _).trans h1; exact nonneg_of_mul_nonneg_left this hL
  refine ⟨L0, ?_⟩
  have e : q' / L' - q / L = ((q' - q) * L - q * (L' - L)) / (L' * L) := by field_simp; ring
  rw [e, abs_div, abs_of_pos (mul_pos L0 hL), div_le_div_iff₀ (mul_pos L0 hL) (by linarith)]
  have n : |(q' - q) * L - q * (L' - L)| ≤ 2 * ε * L * L := by
    refine (abs_sub _ _).trans ?_
    rw [abs_mul, abs_mul, abs_of_pos hL, abs_of_nonneg hq]
    have x1 := mul_le_mul_of_nonneg_right h2 hL.le
    have x2 := mul_le_mul hqL h1 (abs_nonneg _) hL.le
    nlinarith
  have x3 : (1 - ε) * L ≤ L' := by linarith
  calc _ ≤ 2 * ε * L * L * (1 - ε) := mul_le_mul_of_nonneg_right n (by linarith)
    _ = 2 * ε * (((1 - ε) * L) * L) := by ring
    _ ≤ 2 * ε * (L' * L) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right x3 hL.le) (by linarith)

end Surpyval.SemiparametricExactTies

#print axioms Surpyval.SemiparametricExactTies.ties_rule
#print axioms Surpyval.SemiparametricExactTies.ties_ends
#print axioms Surpyval.SemiparametricExactTies.ties_means
