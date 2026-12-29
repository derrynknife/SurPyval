import SurpyvalProofs.NormalRegression
import SurpyvalProofs.NormalHazard

/-!
# The normal law beyond a point and between two

Lemmas 1 and 2 of `docs/proofs/normal_direct.rst`.

`bell` is the bell curve and `area v` the area under it up to `v`, so the density is `bell / allArea` and the chance to be below `v` is `area v / allArea` (`normalChance`, `normalDens` of `NormalRegression.lean`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.NormalDirectLaw

/-! ## Lemma 1: up to a point -/

/-- `ψ(v) = -log Φ(v)`. -/
noncomputable def psi (v : ℝ) : ℝ := -log (area v / allArea)

/-- `h = φ(v) / Φ(v)`. -/
noncomputable def ratio (v : ℝ) : ℝ := bell v / area v

/-- `m = v + h`. -/
noncomputable def left (v : ℝ) : ℝ := v + ratio v

/-- The second slope `h m` of `ψ`. -/
noncomputable def psiBend (v : ℝ) : ℝ := ratio v * left v

lemma ratio_eq (v : ℝ) : ratio v = hazN (-v) := by
  rw [ratio, hazN, bell_neg, tailN, ← area_neg, neg_neg]

lemma left_eq (v : ℝ) : left v = hazN (-v) - -v := by rw [left, ratio_eq]; ring

lemma ratio_pos (v : ℝ) : 0 < ratio v := div_pos (bell_pos v) (area_pos v)

lemma hasDeriv_psi (v : ℝ) : HasDerivAt psi (-ratio v) v := by
  have h := (((hasDeriv_area v).div_const allArea).log (div_pos (area_pos v) allArea_pos).ne').neg
  refine h.congr_deriv ?_
  have := (area_pos v).ne'; have := allArea_pos.ne'
  rw [ratio]; field_simp

lemma hasDeriv_ratio (v : ℝ) : HasDerivAt ratio (-psiBend v) v := by
  have h := (hasDeriv_bell v).div (hasDeriv_area v) (area_pos v).ne'
  refine h.congr_deriv ?_
  have := (area_pos v).ne'
  rw [psiBend, left, ratio]; field_simp; ring

lemma hasDeriv_left (v : ℝ) : HasDerivAt left (1 - psiBend v) v := by
  refine ((hasDerivAt_id v).add (hasDeriv_ratio v)).congr_deriv ?_
  ring

/-- **Lemma 1** of normal_direct.rst. With `h = φ(v) / Φ(v)` and `m = v + h`: `m > 0`; the slope of `ψ = -log Φ` is `-h`, its second slope `h m` is between 0 and 1; the slope of `m`, `1 - h m`, is between 0 and 1; and that of the log of
`ψ''` is between `-m` and 0. -/
theorem normal_up_to (v : ℝ) :
    0 < left v ∧ HasDerivAt psi (-ratio v) v ∧ HasDerivAt (fun v => -ratio v) (psiBend v) v ∧ (0 < psiBend v ∧ psiBend v < 1) ∧
      (∃ d, HasDerivAt left d v ∧ 0 < d ∧ d < 1) ∧ ∃ d, HasDerivAt (fun v => log (psiBend v)) d v ∧ -left v ≤ d ∧ d ≤ 0 := by
  have m0 : 0 < left v := by rw [left_eq]; exact sub_pos.2 (lt_hazN _)
  have h0 := ratio_pos v
  have eb : psiBend v = hazN (-v) * (hazN (-v) - -v) := by rw [psiBend, left_eq, ratio_eq]
  have b := hazN_slope (-v)
  rw [← eb] at b
  refine ⟨m0, hasDeriv_psi v, ((hasDeriv_ratio v).neg).congr_deriv (neg_neg _), b, ⟨_, hasDeriv_left v, by linarith [b.2], by linarith [b.1]⟩, -left v + (1 - psiBend v) / left v, ?_, ?_, ?_⟩
  · refine (((hasDeriv_ratio v).mul (hasDeriv_left v)).log b.1.ne').congr_deriv ?_
    rw [Pi.mul_apply, psiBend]; field_simp
  · have : 0 < (1 - psiBend v) / left v := div_pos (by linarith [b.2]) m0
    linarith
  · -- the second slope of the hazard is above 0
    have k := hazN_bend (-v)
    have k2 : 0 < (hazN (-v) - -v) ^ 2 + hazN (-v) * (hazN (-v) - -v) - 1 := pos_of_mul_pos_right k (hazN_pos _).le |> fun h => h
    rw [← eb, ← left_eq] at k2
    have : (1 - psiBend v) / left v ≤ left v := by rw [div_le_iff₀ m0]; nlinarith
    linarith

lemma left_pos (v : ℝ) : 0 < left v := (normal_up_to v).1
lemma psiBend_pos (v : ℝ) : 0 < psiBend v := (normal_up_to v).2.2.2.1.1

/-- `ψ ≥ 0`, as a chance is at most 1. -/
lemma psi_nonneg (v : ℝ) : 0 ≤ psi v :=
  neg_nonneg.2 (log_nonpos (div_pos (area_pos v) allArea_pos).le ((div_le_one allArea_pos).2 (area_lt_all v).le))

lemma left_mono : Monotone left := monotone_of_deriv_nonneg (fun v => (hasDeriv_left v).differentiableAt) fun v => by
  rw [(hasDeriv_left v).deriv]; linarith [(normal_up_to v).2.2.2.1.2]

/-- A move by `d` lets the second slope fall by at most the factor `e^(-|d| max(m + 1/2, 1))`, for `|d| ≤ 1`: down not at all. -/
lemma psiBend_slow (v d : ℝ) (hd : |d| ≤ 1) : exp (-(|d| * (left v + 1 / 2))) * psiBend v ≤ psiBend (v + d) := by
  have dl : ∀ x, ∃ e, HasDerivAt (fun v => log (psiBend v)) e x ∧ -left x ≤ e ∧ e ≤ 0 := fun x => (normal_up_to x).2.2.2.2.2
  choose e he h1 h2 using dl
  have pv := psiBend_pos v
  have pd := psiBend_pos (v + d)
  have key : log (psiBend v) - |d| * (left v + 1 / 2) ≤ log (psiBend (v + d)) := by
    have m0 := left_pos v
    rcases le_total d 0 with h | h
    · have anti : Antitone fun v => log (psiBend v) := antitone_of_deriv_nonpos (fun x => (he x).differentiableAt) fun x => by rw [(he x).deriv]; exact h2 x
      have : log (psiBend v) ≤ log (psiBend (v + d)) := anti (show v + d ≤ v by linarith)
      have : 0 ≤ |d| * (left v + 1 / 2) := by positivity
      linarith
    · rw [abs_of_nonneg h] at hd ⊢
      -- `left (v + w) ≤ left v + w`
      have up : ∀ w ∈ Icc 0 d, left (v + w) ≤ left v + w := fun w hw => by
        have mono : Monotone fun x => x - left x := monotone_of_deriv_nonneg (fun x => ((hasDerivAt_id x).sub (hasDeriv_left x)).differentiableAt) fun x => by
          have := ((hasDerivAt_id x).sub (hasDeriv_left x)).deriv
          rw [show deriv (fun x => x - left x) x = 1 - (1 - psiBend x) from this]; linarith [psiBend_pos x]
        have := mono (show v ≤ v + w by linarith [hw.1])
        simp only at this; linarith
      have dd : ∀ w, HasDerivAt (fun w => log (psiBend (v + w)) + (left v * w + w ^ 2 / 2)) (e (v + w) + (left v + w)) w := fun w => by
        have a : HasDerivAt (fun w : ℝ => v + w) 1 w := (hasDerivAt_id w).const_add v
        have b := HasDerivAt.comp w (he (v + w)) a
        have c := ((hasDerivAt_id w).const_mul (left v)).add ((hasDerivAt_pow 2 w).div_const 2)
        refine (b.add c).congr_deriv ?_
        push_cast; ring
      have mono : MonotoneOn (fun w => log (psiBend (v + w)) + (left v * w + w ^ 2 / 2)) (Icc 0 d) :=
        monotoneOn_of_deriv_nonneg (convex_Icc 0 d) (fun w _ => (dd w).continuousAt.continuousWithinAt) (fun w _ => (dd w).differentiableAt.differentiableWithinAt) fun w hw => by
          rw [(dd w).deriv]; linarith [h1 (v + w), up w (interior_subset hw)]
      have := mono (left_mem_Icc.2 h) (right_mem_Icc.2 h) h
      simp only [add_zero, mul_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div] at this
      nlinarith
  have := exp_le_exp.2 key
  rw [exp_sub, exp_log pv, exp_log pd, div_eq_mul_inv, ← Real.exp_neg] at this
  linarith

/-! ## Lemma 2: between two points -/

/-- The area between, `√(2π) P`. -/
noncomputable def mass (u v : ℝ) : ℝ := area v - area u
/-- `p₁ = φ(η₁) / P`. -/
noncomputable def p1 (u v : ℝ) : ℝ := bell u / mass u v
/-- `p₂ = φ(η₂) / P`. -/
noncomputable def p2 (u v : ℝ) : ℝ := bell v / mass u v
/-- The mean between. -/
noncomputable def mid (u v : ℝ) : ℝ := p1 u v - p2 u v
/-- `e₁ = z̄ - η₁`. -/
noncomputable def e1 (u v : ℝ) : ℝ := mid u v - u
/-- `e₂ = η₂ - z̄`. -/
noncomputable def e2 (u v : ℝ) : ℝ := v - mid u v
/-- `f = -log P`. -/
noncomputable def gapVal (u v : ℝ) : ℝ := -log (mass u v / allArea)

variable {u v : ℝ}

lemma mass_pos (h : u < v) : 0 < mass u v := sub_pos.2 (area_strictMono h)
lemma p1_pos (h : u < v) : 0 < p1 u v := div_pos (bell_pos _) (mass_pos h)
lemma p2_pos (h : u < v) : 0 < p2 u v := div_pos (bell_pos _) (mass_pos h)

/-- `z̄` is the mean of the normal law between the two points. -/
theorem mid_is_mean (u v : ℝ) : mid u v = (∫ z in u..v, z * bell z) / ∫ z in u..v, bell z := by
  have a : ∫ z in u..v, z * bell z = bell u - bell v := by
    have := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := u) (b := v) (f := fun z => -bell z) (f' := fun z => z * bell z)
      (fun z _ => (hasDeriv_bell z).neg.congr_deriv (neg_neg _)) ((continuous_id.mul continuous_bell).intervalIntegrable _ _)
    rw [this]; ring
  rw [a, ← area_sub, mid, p1, p2, mass]; ring

lemma spread_real : spread (u : EReal) v = 1 - p1 u v * e1 u v - p2 u v * e2 u v := by
  simp only [spread, areaE_coe, bellE_coe, sideE_coe, p1, p2, e1, e2, mid, mass]; ring

/-- And `s²` its variance. -/
theorem spread_is_variance (h : u < v) : spread (u : EReal) v = (∫ z in u..v, (z - mid u v) ^ 2 * bell z) / ∫ z in u..v, bell z := by
  have P := (mass_pos h).ne'
  have a : ∫ z in u..v, (z - mid u v) ^ 2 * bell z = mass u v + (u * bell u - v * bell v) - 2 * mid u v * (bell u - bell v) + mid u v ^ 2 * mass u v := by
    have := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := u) (b := v) (f := fun z => area z - z * bell z + 2 * mid u v * bell z + mid u v ^ 2 * area z) (f' := fun z => (z - mid u v) ^ 2 * bell z)
      (fun z _ => by
        refine ((((hasDeriv_area z).sub ((hasDerivAt_id z).mul (hasDeriv_bell z))).add ((hasDeriv_bell z).const_mul (2 * mid u v))).add ((hasDeriv_area z).const_mul (mid u v ^ 2))).congr_deriv ?_
        simp only [id]; ring)
      ((((continuous_id.sub continuous_const).pow 2).mul continuous_bell).intervalIntegrable _ _)
    rw [this, mass]; ring
  rw [a, ← area_sub]
  change _ = _ / mass u v
  have : bell u - bell v = mid u v * mass u v := by rw [mid, p1, p2]; field_simp
  rw [this]
  have e : spread (u : EReal) v = 1 + (u * bell u - v * bell v) / mass u v - mid u v ^ 2 := by
    simp only [spread, areaE_coe, bellE_coe, sideE_coe, p1, p2, mid, mass]; ring
  rw [e]; field_simp; ring

lemma e2_eq (h : u < v) : e2 u v = first (u : EReal) v / zeroth (u : EReal) v := by
  have P := (mass_pos h).ne'
  have : zeroth (u : EReal) v = mass u v := rfl
  rw [this, first, this, bellE_coe, e2, mid, p1, p2]; field_simp; ring

lemma e2_pos (h : u < v) : 0 < e2 u v := by
  have h' : (u : EReal) < v := EReal.coe_lt_coe_iff.2 h
  rw [e2_eq h]; exact div_pos (first_pos h') (zeroth_pos h')

lemma mass_neg : mass (-v) (-u) = mass u v := by rw [mass, mass, area_neg, area_neg]; ring
lemma mid_neg : mid (-v) (-u) = -mid u v := by rw [mid, mid, p1, p2, p1, p2, mass_neg, bell_neg, bell_neg]; ring
lemma e1_neg : e1 u v = e2 (-v) (-u) := by rw [e1, e2, mid_neg]; ring

lemma e1_pos (h : u < v) : 0 < e1 u v := by rw [e1_neg]; exact e2_pos (neg_lt_neg h)

lemma spread_le_e2 (h : u < v) : spread (u : EReal) v ≤ e2 u v ^ 2 := by
  have h' : (u : EReal) < v := EReal.coe_lt_coe_iff.2 h
  have P := zeroth_pos h'
  have k := third_step h'
  rw [spread_eq h', e2_eq h]
  have : 2 * second (u : EReal) v / zeroth (u : EReal) v ≤ 2 * (first (u : EReal) v / zeroth (u : EReal) v) ^ 2 := by
    rw [div_pow, ← mul_div_assoc, div_le_div_iff₀ P (by positivity)]; nlinarith
  linarith

lemma spread_le_e1 (h : u < v) : spread (u : EReal) v ≤ e1 u v ^ 2 := by
  have := spread_le_e2 (neg_lt_neg h)
  rwa [EReal.coe_neg, EReal.coe_neg, spread_neg, ← e1_neg] at this

section Line

variable {a b : ℝ → ℝ} {a' b' t : ℝ}

lemma hasDeriv_mass (ha : HasDerivAt a a' t) (hb : HasDerivAt b b' t) : HasDerivAt (fun t => mass (a t) (b t)) (bell (b t) * b' - bell (a t) * a') t :=
  ((hasDeriv_area _).comp t hb).sub ((hasDeriv_area _).comp t ha)

/-- **Lemma 2** of normal_direct.rst, the slopes. Where the two points `η₁ < η₂` move with the slopes `a'`, `b'`: those of `f = -log P`, and of `p₁`, `p₂`, `e₁`, `e₂`. -/
theorem normal_between_slopes (h : a t < b t) (ha : HasDerivAt a a' t) (hb : HasDerivAt b b' t) :
    HasDerivAt (fun t => gapVal (a t) (b t)) (p1 (a t) (b t) * a' - p2 (a t) (b t) * b') t ∧
      HasDerivAt (fun t => p1 (a t) (b t)) (p1 (a t) (b t) * (e1 (a t) (b t) * a' - p2 (a t) (b t) * (b' - a'))) t ∧
      HasDerivAt (fun t => p2 (a t) (b t)) (p2 (a t) (b t) * (-(e2 (a t) (b t) * b') - p1 (a t) (b t) * (b' - a'))) t ∧
      HasDerivAt (fun t => e1 (a t) (b t)) (-(spread (a t : EReal) (b t) * a') + p2 (a t) (b t) * e2 (a t) (b t) * (b' - a')) t ∧
      HasDerivAt (fun t => e2 (a t) (b t)) (spread (a t : EReal) (b t) * b' + p1 (a t) (b t) * e1 (a t) (b t) * (b' - a')) t := by
  have P := mass_pos h
  have dm := hasDeriv_mass ha hb
  have d0 : HasDerivAt (fun t => gapVal (a t) (b t)) (p1 (a t) (b t) * a' - p2 (a t) (b t) * b') t := by
    refine (((dm.div_const allArea).log (div_pos P allArea_pos).ne').neg).congr_deriv ?_
    have := allArea_pos.ne'; have := P.ne'
    rw [p1, p2]; field_simp; ring
  have d1 : HasDerivAt (fun t => p1 (a t) (b t)) (p1 (a t) (b t) * (e1 (a t) (b t) * a' - p2 (a t) (b t) * (b' - a'))) t := by
    refine (((hasDeriv_bell _).comp t ha).div dm P.ne').congr_deriv ?_
    have := P.ne'
    simp only [Function.comp, e1, mid, p1, p2]; field_simp; ring
  have d2 : HasDerivAt (fun t => p2 (a t) (b t)) (p2 (a t) (b t) * (-(e2 (a t) (b t) * b') - p1 (a t) (b t) * (b' - a'))) t := by
    refine (((hasDeriv_bell _).comp t hb).div dm P.ne').congr_deriv ?_
    have := P.ne'
    simp only [Function.comp, e2, mid, p1, p2]; field_simp; ring
  refine ⟨d0, d1, d2, ?_, ?_⟩
  · refine ((d1.sub d2).sub ha).congr_deriv ?_
    rw [spread_real]; ring
  · refine (hb.sub (d1.sub d2)).congr_deriv ?_
    rw [spread_real]; ring

/-- The second slope of `f`, the three weights times squares. -/
noncomputable def gapBend (u v a' b' : ℝ) : ℝ := p1 u v * e1 u v * a' ^ 2 + p2 u v * e2 u v * b' ^ 2 + p1 u v * p2 u v * (b' - a') ^ 2

/-- **Lemma 2** of normal_direct.rst, the second slope along a line, on which `a'` and `b'` stay as they are. -/
theorem normal_between_bend (h : a t < b t) (ha : HasDerivAt a a' t) (hb : HasDerivAt b b' t) :
    HasDerivAt (fun t => p1 (a t) (b t) * a' - p2 (a t) (b t) * b') (gapBend (a t) (b t) a' b') t := by
  obtain ⟨-, d1, d2, -, -⟩ := normal_between_slopes h ha hb
  refine ((d1.mul_const a').sub (d2.mul_const b')).congr_deriv ?_
  rw [gapBend]; ring

end Line

/-- **Lemma 2** of normal_direct.rst, the sizes: `e₁, e₂ > 0`, and the variance `s² = 1 - p₁ e₁ - p₂ e₂` is above 0 and at most `e₁²` and `e₂²`. -/
theorem normal_between_sizes (h : u < v) :
    0 < e1 u v ∧ 0 < e2 u v ∧ spread (u : EReal) v = 1 - p1 u v * e1 u v - p2 u v * e2 u v ∧ 0 < spread (u : EReal) v ∧ spread (u : EReal) v ≤ e1 u v ^ 2 ∧ spread (u : EReal) v ≤ e2 u v ^ 2 :=
  ⟨e1_pos h, e2_pos h, spread_real, spread_pos (EReal.coe_lt_coe_iff.2 h), spread_le_e1 h, spread_le_e2 h⟩

lemma gapVal_nonneg (h : u < v) : 0 ≤ gapVal u v := by
  refine neg_nonneg.2 (log_nonpos (div_pos (mass_pos h) allArea_pos).le ((div_le_one allArea_pos).2 ?_))
  rw [mass]; linarith [area_lt_all v, area_pos u]

/-- The chance between two points is at most their distance over `√(2π)`. -/
lemma gapVal_near (h : u < v) : -log ((v - u) / allArea) ≤ gapVal u v := by
  refine neg_le_neg (log_le_log (div_pos (mass_pos h) allArea_pos) (div_le_div_of_nonneg_right ?_ allArea_pos.le))
  have anti : Antitone fun x => area x - x := antitone_of_deriv_nonpos (fun x => ((hasDeriv_area x).sub (hasDerivAt_id x)).differentiableAt) fun x => by
    rw [show deriv (fun x => area x - x) x = bell x - 1 from ((hasDeriv_area x).sub (hasDerivAt_id x)).deriv]
    have : bell x ≤ 1 := exp_le_one_iff.2 (by nlinarith [sq_nonneg x])
    linarith
  have := anti h.le
  simp only at this
  rw [mass]; linarith

end Surpyval.NormalDirectLaw

#print axioms Surpyval.NormalDirectLaw.normal_up_to
#print axioms Surpyval.NormalDirectLaw.mid_is_mean
#print axioms Surpyval.NormalDirectLaw.spread_is_variance
#print axioms Surpyval.NormalDirectLaw.normal_between_slopes
#print axioms Surpyval.NormalDirectLaw.normal_between_bend
#print axioms Surpyval.NormalDirectLaw.normal_between_sizes
