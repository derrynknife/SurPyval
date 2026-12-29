import SurpyvalProofs.RecurrentFrailtyNormalLimit

/-!
# Recurrent events with a log-normal frailty: ends that are skewed to the left

Theorem 22 of `recurrent_frailty.rst`, and what it uses of the log of an exponential variable: its third
central moment is below 0.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions hiding Data
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyBounded Surpyval.RecurrentFrailtyBest
open Surpyval.RecurrentFrailtyEnds Surpyval.RecurrentFrailtyGumbel Surpyval.RecurrentFrailtyRegress
open Surpyval.RecurrentFrailtyNormalLimit

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtySkew

/-! ## The moments of the log of an exponential variable -/

lemma moment_integrable (m : ℝ) (n : ℕ) : Integrable fun x => gum x * (x - m) ^ n := by
  have hx := (exp_abs_integrable (show (0 : ℝ) < 1 / 2 by norm_num)).const_mul (2 ^ n * n.factorial * exp (|m| / 2))
  refine hx.mono' (by have := gum_continuous; fun_prop) (ae_of_all _ fun x => ?_)
  rw [norm_mul, Real.norm_of_nonneg (gum_pos x).le, norm_pow, Real.norm_eq_abs]
  have h1 := pow_div_factorial_le_exp (|x - m| / 2) (by positivity) n
  have h2 : |x - m| ≤ |x| + |m| := abs_sub _ _
  rw [div_le_iff₀ (by positivity), div_pow, div_le_iff₀ (by positivity)] at h1
  calc _ ≤ exp (-|x|) * (exp (|x - m| / 2) * n.factorial * 2 ^ n) := by
        gcongr; exact gum_le x
    _ ≤ exp (-|x|) * (exp (|x| / 2 + |m| / 2) * n.factorial * 2 ^ n) := by gcongr; linarith
    _ = 2 ^ n * n.factorial * exp (|m| / 2) * (exp (-|x|) * exp (|x| / 2)) := by rw [exp_add]; ring
    _ = _ := by rw [← exp_add]; ring_nf

/-- The mean of the log of an exponential variable. -/
noncomputable def centre : ℝ := ∫ x, gum x * x

/-- Its central moments. -/
noncomputable def central (n : ℕ) : ℝ := ∫ x, gum x * (x - centre) ^ n

lemma central_one : central 1 = 0 := by
  have h1 := moment_integrable 0 1
  simp only [sub_zero, pow_one] at h1
  simp only [central, pow_one, mul_sub]
  rw [integral_sub h1 (gum_integrable.mul_const _), integral_mul_const, gum_mass, one_mul, centre, sub_self]

lemma central_zero : central 0 = 1 := by simp [central, gum_mass]

/-- How much higher the density is on the right of the mean than on the left. -/
noncomputable def lean (y : ℝ) : ℝ := gum (centre + y) - gum (centre - y)

lemma half_line (n : ℕ) (hn : Odd n) : IntegrableOn (fun y => y ^ n * lean y) (Ioi 0) ∧
    central n = ∫ y in Ioi 0, y ^ n * lean y := by
  have i0 : Integrable fun y => gum (centre + y) * y ^ n := by
    have := (moment_integrable centre n).comp_add_left centre
    simpa using this
  have i1 : Integrable fun y => gum (centre - y) * y ^ n := by
    have h := i0.comp_neg.neg
    refine h.congr (ae_of_all _ fun y => ?_)
    simp only [Pi.neg_apply, hn.neg_pow, sub_eq_add_neg]; ring
  have e1 : ∀ y, y ^ n * lean y = gum (centre + y) * y ^ n - gum (centre - y) * y ^ n := fun y => by
    unfold lean; ring
  refine ⟨by simp only [e1]; exact (i0.sub i1).integrableOn, ?_⟩
  have h1 : central n = ∫ y, gum (centre + y) * y ^ n := by
    have := integral_add_left_eq_self (μ := volume) (fun x => gum x * (x - centre) ^ n) centre
    simpa [central] using this.symm
  have h2 : ∫ y in Iic 0, gum (centre + y) * y ^ n = -∫ y in Ioi 0, gum (centre - y) * y ^ n := by
    have := integral_comp_neg_Ioi (0 : ℝ) (fun y => gum (centre + y) * y ^ n)
    rw [neg_zero] at this
    rw [← this, ← integral_neg]
    refine setIntegral_congr_fun measurableSet_Ioi fun y _ => ?_
    simp only [hn.neg_pow, sub_eq_add_neg]; ring
  simp only [e1]
  rw [h1, integral_sub i0.integrableOn i1.integrableOn, ← intervalIntegral.integral_Iic_add_Ioi (b := (0 : ℝ))
    i0.integrableOn i0.integrableOn, h2]
  ring

/-- The log of the ratio of the two densities. -/
noncomputable def ratio (y : ℝ) : ℝ := 2 * y - 2 * exp centre * sinh y

lemma ratio_concave : StrictConcaveOn ℝ (Ici 0) ratio := by
  have h : StrictConvexOn ℝ (Ici (0 : ℝ)) sinh := by
    refine strictConvexOn_of_deriv2_pos (convex_Ici 0) continuous_sinh.continuousOn fun x hx => ?_
    rw [interior_Ici] at hx
    simp only [Function.iterate_succ, Function.iterate_zero, Function.comp, id, Real.deriv_sinh, Real.deriv_cosh]
    exact sinh_pos_iff.2 hx
  refine ⟨convex_Ici 0, fun x hx y hy hxy a b ha hb hab => ?_⟩
  have h1 := h.2 hx hy hxy ha hb hab
  simp only [smul_eq_mul] at h1 ⊢
  have h2 := mul_lt_mul_of_pos_left h1 (show 0 < 2 * exp centre by positivity)
  unfold ratio; linarith

lemma lean_sign (y : ℝ) : (0 < ratio y → 0 < lean y) ∧ (ratio y < 0 → lean y < 0) := by
  have e : centre + y - exp (centre + y) - (centre - y - exp (centre - y)) = ratio y := by
    rw [ratio, sinh_eq, sub_eq_add_neg centre y, exp_add, exp_add]; ring
  constructor <;> intro h <;> unfold lean gum
  · exact sub_pos.2 (exp_lt_exp.2 (by linarith))
  · exact sub_neg.2 (exp_lt_exp.2 (by linarith))

lemma negative {f : ℝ → ℝ} (hi : IntegrableOn f (Ioi 0)) (h : ∀ y, 0 < y → f y ≤ 0) {a : ℝ}
    (ha : 0 < a) (hlt : ∀ y, 0 < y → y < a → f y < 0) : ∫ y in Ioi 0, f y < 0 := by
  have h1 : 0 < ∫ y in Ioi 0, -f y := by
    refine (setIntegral_pos_iff_support_of_nonneg_ae ?_ hi.neg).2 ?_
    · exact (ae_restrict_iff' measurableSet_Ioi).2 (ae_of_all _ fun y hy => by
        show 0 ≤ -f y
        have := h y hy; linarith)
    · refine lt_of_lt_of_le (b := volume (Ioo 0 a)) (by simp [ha]) (measure_mono fun y hy => ⟨?_, hy.1⟩)
      have := hlt y hy.1 hy.2
      show -f y ≠ 0
      linarith
  rw [integral_neg] at h1; linarith

/-- The third central moment of the log of an exponential variable is below 0. -/
theorem central_three : central 3 < 0 := by
  obtain ⟨i1, e1⟩ := half_line 1 odd_one
  obtain ⟨i3, e3⟩ := half_line 3 (by decide)
  rw [central_one] at e1
  have r0 : ratio 0 = 0 := by simp [ratio]
  have rc : Continuous ratio := by
    have := continuous_sinh; unfold ratio; fun_prop
  -- the ratio is 0 at one place on the right
  have hz : ∃ y₀, 0 < y₀ ∧ ratio y₀ = 0 := by
    by_contra hcon
    push Not at hcon
    have hfar : ∃ y, 0 < y ∧ ratio y < 0 := by
      set c := exp centre with hc
      have hc0 : 0 < c := exp_pos _
      obtain ⟨y, hy⟩ : ∃ y, y = 4 / c + 1 := ⟨_, rfl⟩
      have hy0 : 0 < y := by rw [hy]; positivity
      have hcy : c * y = 4 + c := by rw [hy]; field_simp
      refine ⟨y, hy0, ?_⟩
      have h3 := quadratic_le_exp_of_nonneg hy0.le
      have h4 : exp (-y) ≤ 1 := exp_le_one_iff.2 (by linarith)
      have h2 : y ^ 2 / 4 ≤ sinh y := by rw [sinh_eq]; linarith
      have h6 : c * (y ^ 2 / 4) ≤ c * sinh y := by gcongr
      have h7 : c * (y ^ 2 / 4) = (4 + c) * y / 4 := by rw [← hcy]; ring
      have h8 : 0 < c * y := by positivity
      unfold ratio
      rw [← hc]; linarith
    obtain ⟨y₁, hy₁, hr₁⟩ := hfar
    have hneg : ∀ y, 0 < y → ratio y < 0 := fun y hy => by
      by_contra h0
      push Not at h0
      obtain ⟨z, hz, hz0⟩ := isPreconnected_Ioi.intermediate_value (show y₁ ∈ Ioi (0 : ℝ) from hy₁)
        (show y ∈ Ioi (0 : ℝ) from hy) rc.continuousOn ⟨hr₁.le, h0⟩
      exact hcon z hz hz0
    have := negative i1 (fun y hy => by
      have := (lean_sign y).2 (hneg y hy); rw [pow_one]; nlinarith) one_pos fun y hy _ => by
        have := (lean_sign y).2 (hneg y hy); rw [pow_one]; nlinarith
    linarith
  obtain ⟨y₀, hy₀, hr₀⟩ := hz
  have left : ∀ y, 0 < y → y < y₀ → 0 < ratio y := fun y hy hy' => by
    have h := ratio_concave.2 (show (0 : ℝ) ∈ Ici 0 from mem_Ici.2 le_rfl) (show y₀ ∈ Ici (0 : ℝ) from hy₀.le) hy₀.ne
      (sub_pos.2 ((div_lt_one hy₀).2 hy')) (div_pos hy hy₀) (sub_add_cancel 1 (y / y₀))
    simp only [smul_eq_mul, r0, hr₀, mul_zero, add_zero, zero_add, div_mul_cancel₀ _ hy₀.ne'] at h
    exact h
  have right : ∀ y, y₀ < y → ratio y < 0 := fun y hy => by
    have hy0 : 0 < y := hy₀.trans hy
    have h := ratio_concave.2 (show (0 : ℝ) ∈ Ici 0 from mem_Ici.2 le_rfl) (show y ∈ Ici (0 : ℝ) from hy0.le) hy0.ne
      (sub_pos.2 ((div_lt_one hy0).2 hy)) (div_pos hy₀ hy0) (sub_add_cancel 1 (y₀ / y))
    simp only [smul_eq_mul, r0, mul_zero, zero_add, div_mul_cancel₀ _ hy0.ne', hr₀] at h
    exact (mul_neg_iff.1 h).resolve_right (fun h => absurd h.1 (not_lt.2 (by positivity))) |>.2
  have e : central 3 = ∫ y in Ioi 0, (y ^ 3 - y₀ ^ 2 * y ^ 1) * lean y := by
    have : ∀ y, (y ^ 3 - y₀ ^ 2 * y ^ 1) * lean y = y ^ 3 * lean y - y₀ ^ 2 * (y ^ 1 * lean y) := fun y => by ring
    simp only [this]
    rw [integral_sub i3 (i1.const_mul _), integral_const_mul, ← e1, e3]; ring
  have i : IntegrableOn (fun y => (y ^ 3 - y₀ ^ 2 * y ^ 1) * lean y) (Ioi 0) :=
    (i3.sub (i1.const_mul (y₀ ^ 2))).congr (ae_of_all _ fun y => by simp only [Pi.sub_apply]; ring)
  have fac : ∀ y : ℝ, y ^ 3 - y₀ ^ 2 * y ^ 1 = y * (y + y₀) * (y - y₀) := fun y => by ring
  rw [e]
  refine negative i (fun y hy => ?_) hy₀ fun y hy hy' => ?_
  · rw [fac]
    rcases lt_trichotomy y y₀ with h | h | h
    · exact (mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (by positivity) (by linarith)) ((lean_sign y).1 (left y hy h))).le
    · rw [h]; simp
    · exact (mul_neg_of_pos_of_neg (mul_pos (by positivity) (by linarith)) ((lean_sign y).2 (right y h))).le
  · rw [fac]
    exact mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (by positivity) (by linarith)) ((lean_sign y).1 (left y hy hy'))

/-! ## Next to the limit -/

/-- The third Taylor polynomial of the exponential is nowhere above it. -/
lemma cubic_le_exp (u : ℝ) : 1 + u + u ^ 2 / 2 + u ^ 3 / 6 ≤ exp u := by
  have hd : ∀ u, HasDerivAt (fun u => exp u - (1 + u + u ^ 2 / 2 + u ^ 3 / 6)) (exp u - (1 + u + u ^ 2 / 2)) u := fun u => by
    have h := (hasDerivAt_exp u).sub ((((hasDerivAt_id u).const_add 1).add ((hasDerivAt_pow 2 u).div_const 2)).add
      ((hasDerivAt_pow 3 u).div_const 6))
    refine HasDerivAt.congr_deriv (f := fun u => exp u - (1 + u + u ^ 2 / 2 + u ^ 3 / 6)) h ?_
    push_cast; ring
  have hd2 : ∀ u, HasDerivAt (fun u => exp u - (1 + u + u ^ 2 / 2)) (exp u - (1 + u)) u := fun u => by
    have h := (hasDerivAt_exp u).sub (((hasDerivAt_id u).const_add 1).add ((hasDerivAt_pow 2 u).div_const 2))
    refine HasDerivAt.congr_deriv (f := fun u => exp u - (1 + u + u ^ 2 / 2)) h ?_
    push_cast; ring
  have hm : Monotone fun u => exp u - (1 + u + u ^ 2 / 2) :=
    monotone_of_deriv_nonneg (fun u => (hd2 u).differentiableAt) fun u => by
      rw [(hd2 u).deriv]; have := add_one_le_exp u; linarith
  have h0 : exp 0 - (1 + 0 + 0 ^ 2 / 2 + 0 ^ 3 / 6) = (0 : ℝ) := by simp
  rcases le_total 0 u with h | h
  · have hmono : MonotoneOn (fun u => exp u - (1 + u + u ^ 2 / 2 + u ^ 3 / 6)) (Ici 0) := by
      refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun u _ => (hd u).continuousAt.continuousWithinAt)
        (fun u _ => (hd u).differentiableAt.differentiableWithinAt) fun u hu => ?_
      rw [(hd u).deriv]
      have := hm (interior_subset hu : (0 : ℝ) ≤ u)
      simpa using this
    have := hmono (mem_Ici.2 le_rfl) h h
    simp only at this; linarith
  · have hanti : AntitoneOn (fun u => exp u - (1 + u + u ^ 2 / 2 + u ^ 3 / 6)) (Iic 0) := by
      refine antitoneOn_of_deriv_nonpos (convex_Iic 0) (fun u _ => (hd u).continuousAt.continuousWithinAt)
        (fun u _ => (hd u).differentiableAt.differentiableWithinAt) fun u hu => ?_
      rw [(hd u).deriv]
      have := hm (interior_subset hu : u ≤ (0 : ℝ))
      simpa using this
    have := hanti h (mem_Iic.2 le_rfl) h
    simp only at this; linarith

/-- What is left of order 4 and more. -/
noncomputable def rest (ζ r : ℝ) : ℝ :=
  central 4 * (1 / 8 - ζ ^ 2 / 4) + r * (central 5 * ζ / 8) - r ^ 2 * (central 6 / 48)

/-- The density next to `q = 0`, with the mean kept: `ζ` is the end in units of `ρ`, and `r = q / ρ`. -/
lemma avg_ge {ρ : ℝ} (hρ : 0 < ρ) (r ζ : ℝ) :
    nor ζ * (1 + (r ^ 2 * (central 2 * (ζ ^ 2 - 1) / 2) + r ^ 3 * (central 3 * (ζ ^ 3 - 3 * ζ) / 6) + r ^ 4 * rest ζ r)) ≤
      avg nor (r * ρ) ρ (ρ * ζ + r * ρ * centre) := by
  set p : ℝ → ℝ := fun x => gum x * (x - centre) ^ 0 + r * ζ * (gum x * (x - centre) ^ 1) +
    r ^ 2 * ((ζ ^ 2 - 1) / 2) * (gum x * (x - centre) ^ 2) + r ^ 3 * ((ζ ^ 3 - 3 * ζ) / 6) * (gum x * (x - centre) ^ 3) +
    r ^ 4 * (1 / 8 - ζ ^ 2 / 4) * (gum x * (x - centre) ^ 4) + r ^ 5 * (ζ / 8) * (gum x * (x - centre) ^ 5) +
    -(r ^ 6 / 48) * (gum x * (x - centre) ^ 6) with hp
  have i := moment_integrable centre
  have j0 := i 0
  have j1 := (i 1).const_mul (r * ζ)
  have j2 := (i 2).const_mul (r ^ 2 * ((ζ ^ 2 - 1) / 2))
  have j3 := (i 3).const_mul (r ^ 3 * ((ζ ^ 3 - 3 * ζ) / 6))
  have j4 := (i 4).const_mul (r ^ 4 * (1 / 8 - ζ ^ 2 / 4))
  have j5 := (i 5).const_mul (r ^ 5 * (ζ / 8))
  have j6 := (i 6).const_mul (-(r ^ 6 / 48))
  have k1 : Integrable fun x => gum x * (x - centre) ^ 0 + r * ζ * (gum x * (x - centre) ^ 1) := j0.add j1
  have k2 : Integrable fun x => gum x * (x - centre) ^ 0 + r * ζ * (gum x * (x - centre) ^ 1) +
    r ^ 2 * ((ζ ^ 2 - 1) / 2) * (gum x * (x - centre) ^ 2) := k1.add j2
  have k3 : Integrable fun x => gum x * (x - centre) ^ 0 + r * ζ * (gum x * (x - centre) ^ 1) +
    r ^ 2 * ((ζ ^ 2 - 1) / 2) * (gum x * (x - centre) ^ 2) + r ^ 3 * ((ζ ^ 3 - 3 * ζ) / 6) * (gum x * (x - centre) ^ 3) :=
    k2.add j3
  have k4 : Integrable fun x => gum x * (x - centre) ^ 0 + r * ζ * (gum x * (x - centre) ^ 1) +
    r ^ 2 * ((ζ ^ 2 - 1) / 2) * (gum x * (x - centre) ^ 2) + r ^ 3 * ((ζ ^ 3 - 3 * ζ) / 6) * (gum x * (x - centre) ^ 3) +
    r ^ 4 * (1 / 8 - ζ ^ 2 / 4) * (gum x * (x - centre) ^ 4) := k3.add j4
  have k5 : Integrable fun x => gum x * (x - centre) ^ 0 + r * ζ * (gum x * (x - centre) ^ 1) +
    r ^ 2 * ((ζ ^ 2 - 1) / 2) * (gum x * (x - centre) ^ 2) + r ^ 3 * ((ζ ^ 3 - 3 * ζ) / 6) * (gum x * (x - centre) ^ 3) +
    r ^ 4 * (1 / 8 - ζ ^ 2 / 4) * (gum x * (x - centre) ^ 4) + r ^ 5 * (ζ / 8) * (gum x * (x - centre) ^ 5) := k4.add j5
  have hsum : ∫ x, p x = 1 + (r ^ 2 * (central 2 * (ζ ^ 2 - 1) / 2) + r ^ 3 * (central 3 * (ζ ^ 3 - 3 * ζ) / 6) +
      r ^ 4 * rest ζ r) := by
    simp only [hp]
    rw [integral_add k5 j6, integral_add k4 j5, integral_add k3 j4, integral_add k2 j3, integral_add k1 j2,
      integral_add j0 j1]
    simp only [integral_const_mul]
    show central 0 + r * ζ * central 1 + _ * central 2 + _ * central 3 + _ * central 4 + _ * central 5 +
      _ * central 6 = _
    rw [central_zero, central_one, rest]; ring
  rw [← hsum, ← integral_const_mul, avg]
  refine integral_mono ((k5.add j6).const_mul _) (avg_integrable nor_continuous nor_pos nor_le_one _ _ _) fun x => ?_
  set y := r * (x - centre) with hy
  have e1 : (r * ρ * x - (ρ * ζ + r * ρ * centre)) / ρ = y - ζ := by rw [hy]; field_simp; ring
  have e2 : nor (y - ζ) = nor ζ * exp (y * ζ - y ^ 2 / 2) := by
    unfold nor; rw [mul_assoc, ← exp_add]; ring_nf
  have h1 := cubic_le_exp (y * ζ - y ^ 2 / 2)
  have h2 : p x = gum x * (1 + (y * ζ - y ^ 2 / 2) + (y * ζ - y ^ 2 / 2) ^ 2 / 2 + (y * ζ - y ^ 2 / 2) ^ 3 / 6) := by
    simp only [hp, hy]; ring
  show nor ζ * p x ≤ gum x * nor _
  rw [e1, e2, h2]
  have := mul_le_mul_of_nonneg_left h1 (mul_pos (nor_pos ζ) (gum_pos x)).le
  linarith

lemma log_quadratic {w : ℝ} (hw : -(1 / 2) ≤ w) : w - 2 * w ^ 2 ≤ log (1 + w) := by
  have h2 : 0 < 1 + w := by linarith
  rcases le_total 0 w with h | h
  · refine le_trans ?_ (le_log_one_add_of_nonneg h)
    rw [le_div_iff₀ (by linarith)]
    nlinarith [mul_nonneg h (sq_nonneg w), sq_nonneg w]
  · refine le_trans ?_ (one_sub_inv_le_log_of_pos h2)
    rw [show 1 - (1 + w)⁻¹ = w / (1 + w) by field_simp; ring, le_div_iff₀ h2]
    nlinarith [mul_nonneg (sq_nonneg w) (show 0 ≤ 1 + 2 * w by linarith)]

/-! ## Theorem 22 -/

section
variable {ι γ F : Type*} [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  {κ : Type*} [Fintype κ] [IsEmpty κ] {d : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F} {zc : γ → κ → ℝ} {V : γ → ℝ}

/-- The mean of the ends. -/
noncomputable def mean (V : γ → ℝ) : ℝ := (∑ g, V g) / Fintype.card γ

/-- Their standard deviation. -/
noncomputable def dev (V : γ → ℝ) : ℝ := √((∑ g, (V g - mean V) ^ 2) / Fintype.card γ)

lemma sum_dev [Nonempty γ] (V : γ → ℝ) : ∑ g, (V g - mean V) = 0 := by
  have hG : (Fintype.card γ : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mean]; field_simp; ring

lemma dev_pos [Nonempty γ] (hV : ∃ g g', V g ≠ V g') : 0 < dev V ∧
    ∑ g, (V g - mean V) ^ 2 = Fintype.card γ * dev V ^ 2 := by
  have hG : (0 : ℝ) < Fintype.card γ := by exact_mod_cast Fintype.card_pos
  obtain ⟨g, g', hg⟩ := hV
  have h0 : 0 < ∑ g, (V g - mean V) ^ 2 := by
    refine lt_of_le_of_ne (Finset.sum_nonneg fun _ _ => sq_nonneg _) fun h => hg ?_
    have h1 := (Finset.sum_eq_zero_iff_of_nonneg fun g _ => sq_nonneg (V g - mean V)).1 h.symm
    have a := pow_eq_zero_iff (two_ne_zero) |>.1 (h1 g (Finset.mem_univ g))
    have b := pow_eq_zero_iff (two_ne_zero) |>.1 (h1 g' (Finset.mem_univ g'))
    linarith
  have h1 : 0 < (∑ g, (V g - mean V) ^ 2) / Fintype.card γ := div_pos h0 hG
  refine ⟨sqrt_pos.2 h1, ?_⟩
  rw [dev, sq_sqrt h1.le]; field_simp

lemma log_nor (y : ℝ) : log (nor y) = -log √(2 * π) - y ^ 2 / 2 := by
  have : 0 < √(2 * π) := by have := sqrt_two_pi; linarith
  rw [nor, log_mul (inv_pos.2 this).ne' (exp_pos _).ne', log_inv, log_exp]; ring

/-- The best Normal law of numbers has their mean and variance. -/
lemma normal_best [Nonempty γ] (hV : ∃ g g', V g ≠ V g') (a : ℝ) {ρ : ℝ} (hρ : 0 < ρ) :
    ∑ g, log (nor ((V g + a) / ρ) / ρ) ≤ ∑ g, log (nor ((V g - mean V) / dev V) / dev V) := by
  obtain ⟨hs, hS⟩ := dev_pos hV
  have hG : (0 : ℝ) < Fintype.card γ := by exact_mod_cast Fintype.card_pos
  set s := dev V
  set G : ℝ := (Fintype.card γ : ℝ)
  have e : ∀ (u : γ → ℝ) (r : ℝ), 0 < r → ∑ g, log (nor (u g / r) / r) =
      -(G * log √(2 * π)) - G * log r - (∑ g, u g ^ 2) / (2 * r ^ 2) := fun u r hr => by
    have : ∀ g, log (nor (u g / r) / r) = -log √(2 * π) - log r - u g ^ 2 / (2 * r ^ 2) := fun g => by
      rw [log_div (nor_pos _).ne' hr.ne', log_nor]; field_simp; ring
    simp only [this, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← Finset.sum_div]
    ring
  rw [e _ ρ hρ, e _ s hs, hS]
  have h1 : ∑ g, (V g + a) ^ 2 = G * s ^ 2 + G * (mean V + a) ^ 2 := by
    have h2 : ∀ g, (V g + a) ^ 2 = (V g - mean V) ^ 2 + 2 * (mean V + a) * (V g - mean V) + (mean V + a) ^ 2 :=
      fun g => by ring
    simp only [h2, Finset.sum_add_distrib, ← Finset.mul_sum, sum_dev, Finset.sum_const, Finset.card_univ,
      nsmul_eq_mul, hS]
    ring
  have h3 := log_le_sub_one_of_pos (show 0 < s ^ 2 / ρ ^ 2 by positivity)
  rw [log_div (by positivity) (by positivity), log_pow, log_pow] at h3
  push_cast at h3
  have h4 := mul_le_mul_of_nonneg_left h3 (show 0 ≤ G / 2 by positivity)
  have h5 : G * s ^ 2 / (2 * ρ ^ 2) ≤ (∑ g, (V g + a) ^ 2) / (2 * ρ ^ 2) := by
    rw [h1]; gcongr; have : 0 ≤ G * (mean V + a) ^ 2 := by positivity
    linarith
  have h6 : G / 2 * (s ^ 2 / ρ ^ 2 - 1) = G * s ^ 2 / (2 * ρ ^ 2) - G / 2 := by field_simp
  have h7 : G * s ^ 2 / (2 * s ^ 2) = G / 2 := by field_simp
  linarith

/-- **Theorem 22** of recurrent_frailty.rst (enough, log-normal). In Theorem 21 let there be no covariates (`κ`
is empty), let every cluster have an event and one window, from age 0 on a power law, and let the ends `V g`
not be all the same. If `∑ (V g - mean) ^ 3 < 0` there is a best answer. -/
theorem recurrent_skewed_best [Nonempty F] (h : Ends d zc V) (hr : d.range.Nonempty) (hlo : ∀ i, d.lo i = none)
    (h1 : ∀ g, d.count g = 1) (hw : ∀ i i', d.group i = d.group i' → i = i') (hV : ∃ g g', V g ≠ V g')
    (h3 : ∑ g, (V g - mean V) ^ 3 < 0) : ∃ φ θ, Best d lognormalLaw φ θ := by
  obtain ⟨g₁, g₂, hg⟩ := hV
  have hV : ∃ g g', V g ≠ V g' := ⟨g₁, g₂, hg⟩
  have : Nonempty γ := ⟨g₁⟩
  obtain ⟨hs, hS⟩ := dev_pos hV
  have hG : (0 : ℝ) < Fintype.card γ := by exact_mod_cast Fintype.card_pos
  have hsum : ∀ y : γ → ℝ, ∑ f, y (d.group (d.at f)) = ∑ g, y g := fun y => by
    rw [RecurrentFrailtyUnbounded.sum_count d y]; simp [h1]
  have hz : ∀ g (w : κ → ℝ), zc g ⬝ᵥ w = 0 := fun g w => by simp [dotProduct]
  have hend : ∀ i, d.hi i = V (d.group i) := fun i => by
    obtain ⟨i', a, b⟩ := h.last (d.group i)
    rw [← hw i' i a]; rw [b, hw i' i a]
  have hI : ∀ g, ending d V g = 1 := fun g => by
    classical
    obtain ⟨i, a, b⟩ := h.last g
    unfold ending
    rw [Finset.card_eq_one]
    refine ⟨i, ?_⟩
    ext i'
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
    exact ⟨fun hh => hw i' i (hh.1.trans a.symm), fun hh => by rw [hh]; exact ⟨a, b⟩⟩
  -- no direction
  have hn : ∀ x, ¬ d.Direction x := by
    rintro x ⟨hx, he, -⟩
    have h2 : ∀ g, x.1 + x.2.1 * V g = 0 := fun g => by
      obtain ⟨f, rfl⟩ := count_ne_zero d (show d.count g ≠ 0 by rw [h1]; exact one_ne_zero)
      have := he f
      rwa [Watch.lin, h.level, h.slope, hz, h.event, add_zero] at this
    have h4 : x.2.1 = 0 := by
      have a := h2 g₁
      have b := h2 g₂
      have c : x.2.1 * (V g₁ - V g₂) = 0 := by linarith
      exact (mul_eq_zero.1 c).resolve_right (sub_ne_zero.2 hg)
    have h5 : x.1 = 0 := by have := h2 g₁; rw [h4] at this; linarith
    exact hx (Prod.ext h5 (Prod.ext h4 (Subsingleton.elim _ _)))
  have hf : Fresh d := fun i _ => ⟨i, hlo i, rfl⟩
  obtain ⟨B, hB, hiff⟩ := recurrent_ends_lognormal_iff h hn hf hr
  refine hiff.2 ?_
  set s := dev V
  set P := ∑ g, log (nor ((V g - mean V) / s) / s) with hP
  -- the supremum is at the mean and the variance
  have hBP : B ≤ P := hB.2 (by
    rintro _ ⟨η, ρ, hρ, rfl⟩
    have h2 : regress d zc V η ρ = ∑ g, log (nor ((V g + η.1) / ρ) / ρ) := by
      unfold regress
      rw [Finset.filter_eq_empty_iff.2 (fun g _ => by rw [h1]; exact one_ne_zero), Finset.sum_empty, add_zero,
        ← hsum]
      refine Finset.sum_congr rfl fun f _ => ?_
      rw [hI, Nat.cast_one, log_one, sub_zero, place, hz, add_zero]
    rw [h2]; exact normal_best hV _ hρ)
  -- next to it
  set ζ : γ → ℝ := fun g => (V g - mean V) / s with hζ
  have z1 : ∑ g, ζ g = 0 := by simp only [hζ, ← Finset.sum_div, sum_dev, zero_div]
  have z2 : ∑ g, (ζ g ^ 2 - 1) = 0 := by
    simp only [hζ, div_pow, Finset.sum_sub_distrib, ← Finset.sum_div, hS, Finset.sum_const, Finset.card_univ,
      nsmul_eq_mul]
    field_simp; ring
  have z3 : ∑ g, ζ g ^ 3 < 0 := by
    simp only [hζ, div_pow, ← Finset.sum_div]; exact div_neg_of_neg_of_pos h3 (by positivity)
  set α : γ → ℝ := fun g => central 2 * (ζ g ^ 2 - 1) / 2 with hα
  set β : γ → ℝ := fun g => central 3 * (ζ g ^ 3 - 3 * ζ g) / 6 with hβ
  set w : ℝ → γ → ℝ := fun r g => r ^ 2 * α g + r ^ 3 * β g + r ^ 4 * rest (ζ g) r with hw'
  have a0 : ∑ g, α g = 0 := by
    simp only [hα, ← Finset.sum_div, ← Finset.mul_sum, z2]; simp
  have b0 : 0 < ∑ g, β g := by
    simp only [hβ, ← Finset.sum_div, ← Finset.mul_sum, Finset.sum_sub_distrib, z1]
    have := mul_pos_of_neg_of_neg central_three z3
    simp only [mul_zero, sub_zero]; linarith
  set W : ℝ → ℝ := fun r => ∑ g, (β g + r * rest (ζ g) r - 2 * r * (α g + r * β g + r ^ 2 * rest (ζ g) r) ^ 2) with hW
  have hWc : Continuous W := by
    simp only [hW, rest]; fun_prop
  have hW0 : W 0 = ∑ g, β g := by simp [hW]
  have eW : ∀ r, ∑ g, (w r g - 2 * w r g ^ 2) = r ^ 3 * W r := fun r => by
    have : ∀ g, w r g - 2 * w r g ^ 2 = r ^ 2 * α g +
        r ^ 3 * (β g + r * rest (ζ g) r - 2 * r * (α g + r * β g + r ^ 2 * rest (ζ g) r) ^ 2) := fun g => by
      simp only [hw']; ring
    simp only [this]
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, a0]; ring
  have ev1 : ∀ᶠ r in 𝓝[>] (0 : ℝ), 0 < W r :=
    ((hWc.tendsto 0).eventually (lt_mem_nhds (by rw [hW0]; exact b0))).filter_mono nhdsWithin_le_nhds
  have ev2 : ∀ᶠ r in 𝓝[>] (0 : ℝ), ∀ g, -(1 / 2) ≤ w r g := eventually_all.2 fun g => by
    have hc : Continuous fun r => w r g := by simp only [hw', rest]; fun_prop
    have h0 : w 0 g = 0 := by simp [hw']
    exact ((hc.tendsto 0).eventually (le_mem_nhds (by rw [h0]; norm_num))).filter_mono nhdsWithin_le_nhds
  obtain ⟨r, ⟨hr1, hr2⟩, hr0⟩ := ((ev1.and ev2).and self_mem_nhdsWithin).exists
  have hr0 : 0 < r := hr0
  -- the point
  have hq : 0 < r * s := by positivity
  set b := 1 / (r * s) with hb
  have hb0 : 0 < b := by positivity
  have hqb : 1 / b = r * s := by rw [hb, one_div_one_div]
  set t : γ → ℝ := fun g => s * ζ g + r * s * centre with ht
  have htV : ∀ g, t g = V g + (r * s * centre - mean V) := fun g => by
    simp only [ht, hζ]; field_simp; ring
  set φ : ℝ × ℝ × (κ → ℝ) := (b * (r * s * centre - mean V) + log b, b, 0) with hφd
  have hφ : φ ∈ d.range := fun i _ => by rw [h.slope]; exact hb0
  have htop : ∀ g, top zc V φ g = b * t g + log b := fun g => by
    simp only [top, hz, htV, hφd]; ring
  have harea : ∀ g, d.area φ g = exp (b * t g) := fun g => by
    obtain ⟨i, a, -⟩ := h.last g
    have e1 : (Finset.univ.filter fun i => d.group i = g) = {i} := by
      ext i'; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
      exact ⟨fun hh => hw i' i (hh.trans a.symm), fun hh => by rw [hh, a]⟩
    unfold Watch.area
    rw [e1, Finset.sum_singleton, (piece_none d hφ (hlo i)).2, h.slope, lin_end h, hend, sub_self, mul_zero,
      add_zero, a, htop, exp_add, exp_log hb0]
    show exp (b * t g) * b / b = _
    field_simp
  refine ⟨φ, hφ, (s * b) ^ 2, by positivity, hBP.trans ?_⟩
  have k1 := le_lik h hb0 hs (t := t) (fun g => (harea g).le) fun g => by rw [harea]; exact exp_pos _
  have k2 : ∑ f, (top zc V φ (d.group (d.at f)) - b * t (d.group (d.at f)) - log b) = 0 :=
    Finset.sum_eq_zero fun f _ => by rw [htop]; ring
  rw [k2, add_zero, hqb] at k1
  refine le_trans ?_ k1
  unfold shape
  rw [Finset.filter_eq_empty_iff.2 (fun g _ => by rw [h1]; exact one_ne_zero), Finset.sum_empty, add_zero,
    hsum fun g => log (avg nor (r * s) s (t g) / s)]
  have k3 : ∀ g, log (nor ((V g - mean V) / s) / s) + (w r g - 2 * w r g ^ 2) ≤ log (avg nor (r * s) s (t g) / s) := fun g => by
    have a1 := avg_ge hs r (ζ g)
    have a2 : 0 < 1 + w r g := by have := hr2 g; linarith
    have a3 := log_quadratic (hr2 g)
    have a4 : log (nor (ζ g) / s * (1 + w r g)) ≤ log (avg nor (r * s) s (t g) / s) := by
      refine log_le_log (mul_pos (div_pos (nor_pos _) hs) a2) ?_
      rw [div_mul_eq_mul_div]
      exact div_le_div_of_nonneg_right a1 hs.le
    rw [log_mul (div_pos (nor_pos _) hs).ne' a2.ne'] at a4
    linarith
  have k4 := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => k3 g
  rw [Finset.sum_add_distrib, eW] at k4
  have : 0 < r ^ 3 * W r := by positivity
  linarith

end

end Surpyval.RecurrentFrailtySkew

#print axioms Surpyval.RecurrentFrailtySkew.central_three
#print axioms Surpyval.RecurrentFrailtySkew.recurrent_skewed_best
