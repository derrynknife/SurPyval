import SurpyvalProofs.TruncatedClimbRows

/-!
# The second and the fourth moment in a window

For **Lemma E2** of `docs/proofs/truncated.rst`: under the law of the density `exp (-η v)` in a window from `l ≥ 0` to `r`, `E v⁴ ≤ 6 (E v²)²` (`fourth_moment`), and so the covariance of `v` and `v²` is at most
`√5 √(var v) E v²` (`cov_bound`). With the page's proof: the chance to be beyond `x` is compared with `exp (-a x)`, `2 / a² = E v²`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedMoments

section
variable (η l r : ℝ)

/-- The integral of `v ^ k exp (-η v)` over the window. -/
noncomputable def mom (k : ℕ) : ℝ := ∫ y in l..r, y ^ k * exp (-(η * y))

/-- The integral from `x` on. -/
noncomputable def past (x : ℝ) : ℝ := ∫ y in x..r, exp (-(η * y))

variable {η l r}

lemma deriv_past (x : ℝ) : HasDerivAt (past η r) (-exp (-(η * x))) x := by
  have c : Continuous fun y : ℝ => exp (-(η * y)) := by fun_prop
  exact intervalIntegral.integral_hasDerivAt_left (c.intervalIntegrable _ _) c.stronglyMeasurable.stronglyMeasurableAtFilter c.continuousAt

lemma past_pos {x : ℝ} (h : x < r) : 0 < past η r x := intervalIntegral.intervalIntegral_pos_of_pos (Continuous.intervalIntegrable (by fun_prop) _ _) (fun _ => exp_pos _) h

lemma past_end : past η r r = 0 := intervalIntegral.integral_same

/-- By parts: `∫ v² exp (-η v) = l² G l + ∫ 2 v G v`, and the like for the fourth. -/
lemma mom_parts (k : ℕ) : mom η l r (k + 1) = l ^ (k + 1) * past η r l + ∫ y in l..r, (k + 1) * y ^ k * past η r y := by
  have d1 : ∀ y ∈ uIcc l r, HasDerivAt (fun y : ℝ => y ^ (k + 1)) ((k + 1) * y ^ k) y := fun y _ => by simpa using hasDerivAt_pow (k + 1) y
  have cp : Continuous (past η r) := continuous_iff_continuousAt.mpr fun x => (deriv_past x).continuousAt
  have h := intervalIntegral.integral_mul_deriv_eq_deriv_mul d1 (fun y _ => deriv_past (η := η) (r := r) y) (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _)
  rw [past_end, mul_zero, zero_sub] at h
  have e : ∫ y in l..r, y ^ (k + 1) * -exp (-(η * y)) = -mom η l r (k + 1) := by
    unfold mom; rw [← intervalIntegral.integral_neg]; congr 1; funext y; ring
  rw [e] at h; linarith

/-- `log G` is concave up to `r`. -/
lemma past_concave : ConcaveOn ℝ (Iio r) fun x => log (past η r x) := by
  have der : ∀ x ∈ Iio r, HasDerivAt (fun x => log (past η r x)) (-exp (-(η * x)) / past η r x) x := fun x hx => (deriv_past x).log (past_pos hx).ne'
  have anti : AntitoneOn (fun x => -exp (-(η * x)) / past η r x) (Iio r) := by
    intro x hx y hy hxy
    have p := past_pos (η := η) (mem_Iio.mp hx); have q := past_pos (η := η) (mem_Iio.mp hy)
    -- `G x exp (η x)` is the integral of `exp (-η w)` up to `r - x`
    have e : ∀ x, past η r x * exp (η * x) = ∫ w in (0 : ℝ)..(r - x), exp (-(η * w)) := fun x => by
      have := intervalIntegral.integral_comp_add_right (a := 0) (b := r - x) (fun y => exp (-(η * y))) x
      rw [zero_add, sub_add_cancel] at this
      unfold past
      rw [← this, ← intervalIntegral.integral_mul_const]
      congr 1; funext w; rw [← exp_add]; congr 1; ring
    have le : past η r y * exp (η * y) ≤ past η r x * exp (η * x) := by
      rw [e, e]
      exact intervalIntegral.integral_mono_interval le_rfl (by linarith [mem_Iio.mp hy]) (by linarith) (.of_forall fun _ => (exp_pos _).le) (Continuous.intervalIntegrable (by fun_prop) _ _)
    simp only
    rw [div_le_div_iff₀ q p, neg_mul, neg_mul, neg_le_neg_iff]
    have a : exp (-(η * x)) = (exp (η * x))⁻¹ := exp_neg _
    have b : exp (-(η * y)) = (exp (η * y))⁻¹ := exp_neg _
    have a0 := exp_pos (η * x); have b0 := exp_pos (η * y)
    rw [a, b, inv_mul_eq_div, inv_mul_eq_div, div_le_div_iff₀ a0 b0]; exact le
  refine AntitoneOn.concaveOn_of_deriv (convex_Iio r) (fun x hx => (der x hx).continuousAt.continuousWithinAt) (fun x hx => (der x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx y hy hxy => ?_
  rw [(der x (interior_subset hx)).deriv, (der y (interior_subset hy)).deriv]; exact anti (interior_subset hx) (interior_subset hy) hxy

variable (hl : 0 ≤ l) (hlr : l < r)
include hl hlr

/-- Where the chance to be beyond `y` is at least `exp (-a y)`, it is at least that before `y` as well. -/
lemma above_before {a : ℝ} (ha : 0 < a) {x y : ℝ} (h1 : l ≤ x) (h2 : x ≤ y) (h3 : y < r) (h : past η r l * exp (-(a * y)) ≤ past η r y) : past η r l * exp (-(a * x)) ≤ past η r x := by
  rcases h2.eq_or_lt with rfl | h2
  · exact h
  have hy : l < y := h1.trans_lt h2
  have d : 0 < y - l := by linarith
  set s := (x - l) / (y - l) with hs
  have s0 : 0 ≤ s := div_nonneg (by linarith) d.le
  have s1 : s ≤ 1 := (div_le_one d).mpr (by linarith)
  have ex : (1 - s) * l + s * y = x := by rw [hs]; field_simp; ring
  have c := (past_concave (η := η) (r := r)).2 (mem_Iio.mpr hlr) (mem_Iio.mpr h3) (sub_nonneg.mpr s1) s0 (by ring)
  simp only [smul_eq_mul] at c
  rw [ex] at c
  have Z := past_pos (η := η) hlr
  have k := log_le_log (by positivity) h
  rw [log_mul Z.ne' (exp_pos _).ne', log_exp] at k
  rw [← log_le_log_iff (by positivity) (past_pos (h2.trans h3)), log_mul Z.ne' (exp_pos _).ne', log_exp]
  have : s * y ≤ x := by nlinarith
  nlinarith [mul_le_mul_of_nonneg_left k s0, mul_le_mul_of_nonneg_left this ha.le]

lemma mom_pos (k : ℕ) : 0 < mom η l r k := by
  refine intervalIntegral.intervalIntegral_pos_of_pos_on (Continuous.intervalIntegrable (by fun_prop) _ _) (fun y hy => ?_) hlr
  have : 0 < y := hl.trans_lt hy.1; positivity

/-- **`E v⁴ ≤ 6 (E v²)²`.** -/
theorem fourth_moment : mom η l r 4 * mom η l r 0 ≤ 6 * mom η l r 2 ^ 2 := by
  have Z := past_pos (η := η) hlr
  have e0 : mom η l r 0 = past η r l := by unfold mom past; simp
  have p2 := mom_pos (η := η) hl hlr 2
  set z := past η r l with hz
  -- `2 / a² = E v²`
  obtain ⟨a, ha, haq⟩ : ∃ a, 0 < a ∧ mom η l r 2 = 2 * z / a ^ 2 := by
    refine ⟨√(2 * z / mom η l r 2), sqrt_pos.mpr (by positivity), ?_⟩
    rw [sq_sqrt (by positivity)]; field_simp
  have cp : Continuous (past η r) := continuous_iff_continuousAt.mpr fun x => (deriv_past x).continuousAt
  -- the chance beyond `x`, times `z`, is above `z exp (-a x)` up to `x₀` and below it after
  obtain ⟨x₀, x0l, x0r, hb, ha'⟩ : ∃ x₀, l ≤ x₀ ∧ x₀ ≤ r ∧ (∀ x ∈ Ico l x₀, z * exp (-(a * x)) ≤ past η r x) ∧ ∀ x ∈ Ioc x₀ r, past η r x ≤ z * exp (-(a * x)) := by
    set A := {x | l ≤ x ∧ x < r ∧ z * exp (-(a * x)) ≤ past η r x} with hA
    have lA : l ∈ A := ⟨le_rfl, hlr, by have : exp (-(a * l)) ≤ 1 := exp_le_one_iff.mpr (by have := mul_nonneg ha.le hl; linarith)
                                        rw [← hz]; exact mul_le_of_le_one_right Z.le this⟩
    have bA : BddAbove A := ⟨r, fun x hx => hx.2.1.le⟩
    refine ⟨sSup A, le_csSup bA lA, csSup_le ⟨l, lA⟩ fun x hx => hx.2.1.le, fun x hx => ?_, fun x hx => ?_⟩
    · obtain ⟨y, hy, hxy⟩ := exists_lt_of_lt_csSup ⟨l, lA⟩ hx.2
      exact above_before hl hlr ha hx.1 hxy.le hy.2.1 hy.2.2
    · rcases hx.2.eq_or_lt with rfl | h
      · rw [past_end]; positivity
      · by_contra hc
        exact absurd (le_csSup bA (show x ∈ A from ⟨(le_csSup bA lA).trans hx.1.le, h, (not_le.mp hc).le⟩)) (not_le.mpr hx.1)
  have x00 : 0 ≤ x₀ := hl.trans x0l
  -- the moments of the exponential law
  have gam : ∀ k : ℕ, IntegrableOn (fun x : ℝ => x ^ k * exp (-(a * x))) (Ioi 0) ∧ ∫ x in Ioi (0 : ℝ), x ^ k * exp (-(a * x)) = k.factorial / a ^ (k + 1) := fun k => by
    have h := integral_rpow_mul_exp_neg_mul_Ioi (a := (k : ℝ) + 1) (r := a) (by positivity) ha
    have g := Real.GammaIntegral_convergent (s := (k : ℝ) + 1) (by positivity)
    have e : ∀ x : ℝ, x ^ ((k : ℝ) + 1 - 1) = x ^ k := fun x => by rw [add_sub_cancel_right, rpow_natCast]
    simp only [e] at h g
    constructor
    · have := (integrableOn_Ioi_comp_mul_left_iff (fun x : ℝ => exp (-x) * x ^ k) 0 ha).mpr (by rwa [mul_zero])
      refine (this.const_mul (a ^ k)⁻¹).congr (.of_forall fun x => ?_)
      simp only; rw [mul_pow]; field_simp
    · rw [h, Real.Gamma_nat_eq_factorial, one_div, inv_rpow ha.le, ← Nat.cast_succ, rpow_natCast, Nat.succ_eq_add_one]; ring
  -- all is compared times `x (x² - x₀²)`, which changes its sign at `x₀`
  let E : ℝ → ℝ := fun x => z * (x ^ 3 * exp (-(a * x))) - z * x₀ ^ 2 * (x ^ 1 * exp (-(a * x)))
  have Ee : ∀ x, E x = x * (x ^ 2 - x₀ ^ 2) * (z * exp (-(a * x))) := fun x => by simp only [E]; ring
  have Ec : Continuous E := by fun_prop
  have Ei : IntegrableOn E (Ioi 0) := ((gam 3).1.const_mul z).sub ((gam 1).1.const_mul (z * x₀ ^ 2))
  have whole : ∫ x in Ioi (0 : ℝ), E x = z * (6 / a ^ 4) - z * x₀ ^ 2 * (1 / a ^ 2) := by
    simp only [E]
    rw [integral_sub ((gam 3).1.const_mul z) ((gam 1).1.const_mul (z * x₀ ^ 2)), integral_const_mul, integral_const_mul, (gam 3).2, (gam 1).2]
    norm_num [Nat.factorial]
  have parts : ∫ x in Ioi (0 : ℝ), E x = (∫ x in (0 : ℝ)..l, E x) + (∫ x in l..r, E x) + ∫ x in Ioi r, E x := by
    have r0 : 0 ≤ r := hl.trans hlr.le
    rw [intervalIntegral.integral_add_adjacent_intervals (Ec.intervalIntegrable _ _) (Ec.intervalIntegrable _ _), ← Ioc_union_Ioi_eq_Ioi r0,
      setIntegral_union Ioc_disjoint_Ioi_same measurableSet_Ioi (Ei.mono_set Ioc_subset_Ioi_self) (Ei.mono_set (Ioi_subset_Ioi r0)), intervalIntegral.integral_of_le r0]
  have p1 : ∫ x in (0 : ℝ)..l, x * (x ^ 2 - x₀ ^ 2) * z ≤ ∫ x in (0 : ℝ)..l, E x := by
    refine intervalIntegral.integral_mono_on hl (Continuous.intervalIntegrable (by fun_prop) _ _) (Ec.intervalIntegrable _ _) fun x hx => ?_
    rw [Ee]
    have h1 : exp (-(a * x)) ≤ 1 := exp_le_one_iff.mpr (by have := mul_nonneg ha.le hx.1; linarith)
    have h2 : x * (x ^ 2 - x₀ ^ 2) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hx.1 (by have := hx.2; have := hx.1; nlinarith)
    exact mul_le_mul_of_nonpos_left (mul_le_of_le_one_right Z.le h1) h2
  have p3 : ∫ x in l..r, x * (x ^ 2 - x₀ ^ 2) * past η r x ≤ ∫ x in l..r, E x := by
    refine intervalIntegral.integral_mono_on hlr.le (Continuous.intervalIntegrable (by fun_prop) _ _) (Ec.intervalIntegrable _ _) fun x hx => ?_
    rw [Ee]
    have x0 : 0 ≤ x := hl.trans hx.1
    rcases lt_trichotomy x x₀ with h | h | h
    · exact mul_le_mul_of_nonpos_left (hb x ⟨hx.1, h⟩) (mul_nonpos_of_nonneg_of_nonpos x0 (by nlinarith))
    · rw [h]; simp
    · exact mul_le_mul_of_nonneg_left (ha' x ⟨h, hx.2⟩) (mul_nonneg x0 (by nlinarith))
  have p4 : 0 ≤ ∫ x in Ioi r, E x := setIntegral_nonneg measurableSet_Ioi fun x hx => by
    rw [Ee]; have hx : r < x := hx; have : 0 ≤ x ^ 2 - x₀ ^ 2 := by nlinarith
    have : 0 ≤ x := by linarith
    positivity
  -- the moments in the chances to be beyond
  have m2 := mom_parts (η := η) (l := l) (r := r) 1
  have m4 := mom_parts (η := η) (l := l) (r := r) 3
  have q1 : ∫ x in (0 : ℝ)..l, x * (x ^ 2 - x₀ ^ 2) * z = z * (l ^ 4 / 4) - z * x₀ ^ 2 * (l ^ 2 / 2) := by
    have e : (fun x : ℝ => x * (x ^ 2 - x₀ ^ 2) * z) = fun x => z * x ^ 3 - z * x₀ ^ 2 * x ^ 1 := by funext x; ring
    rw [e, intervalIntegral.integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _), intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul, integral_pow, integral_pow]
    norm_num
  have q3 : ∫ x in l..r, x * (x ^ 2 - x₀ ^ 2) * past η r x = (∫ y in l..r, ((3 : ℕ) + 1) * y ^ 3 * past η r y) / 4 - x₀ ^ 2 * ((∫ y in l..r, ((1 : ℕ) + 1) * y ^ 1 * past η r y) / 2) := by
    rw [← intervalIntegral.integral_div, ← intervalIntegral.integral_div, ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _)]
    congr 1; funext x; push_cast; ring
  have key : mom η l r 4 / 4 - x₀ ^ 2 * (mom η l r 2 / 2) ≤ z * (6 / a ^ 4) - x₀ ^ 2 * (z / a ^ 2) := by
    have a1 : mom η l r 4 / 4 - x₀ ^ 2 * (mom η l r 2 / 2) = (∫ x in (0 : ℝ)..l, x * (x ^ 2 - x₀ ^ 2) * z) + ∫ x in l..r, x * (x ^ 2 - x₀ ^ 2) * past η r x := by
      rw [q1, q3, m2, m4]; ring
    have a2 : z * (6 / a ^ 4) - x₀ ^ 2 * (z / a ^ 2) = z * (6 / a ^ 4) - z * x₀ ^ 2 * (1 / a ^ 2) := by ring
    rw [a1, a2, ← whole, parts]; linarith
  have e2 : mom η l r 2 / 2 = z / a ^ 2 := by rw [haq]; ring
  rw [e2] at key
  have last : mom η l r 4 ≤ 24 * z / a ^ 4 := by have : z * (6 / a ^ 4) * 4 = 24 * z / a ^ 4 := by ring
                                                 linarith
  rw [e0, haq]
  calc mom η l r 4 * z ≤ 24 * z / a ^ 4 * z := by gcongr
    _ = 6 * (2 * z / a ^ 2) ^ 2 := by field_simp; ring

/-- The covariance of `v` and `v²`, all times the square of the whole integral: `(E v³ - E v² E v)² ≤ 5 var v (E v²)²`. -/
theorem cov_bound : (mom η l r 3 * mom η l r 0 - mom η l r 2 * mom η l r 1) ^ 2 ≤ 5 * (mom η l r 2 * mom η l r 0 - mom η l r 1 ^ 2) * mom η l r 2 ^ 2 := by
  have p0 := mom_pos (η := η) hl hlr 0
  set m0 := mom η l r 0; set m1 := mom η l r 1 with h1; set m2 := mom η l r 2 with h2; set m3 := mom η l r 3 with h3; set m4 := mom η l r 4 with h4
  have f4 : m4 * m0 ≤ 6 * m2 ^ 2 := fourth_moment hl hlr
  -- the square of `(v² - E v²) + t (v - E v)` has a mean from 0 on
  have sq : ∀ s t : ℝ, 0 ≤ s ^ 2 * (m4 * m0 - m2 ^ 2) + 2 * (s * t) * (m3 * m0 - m2 * m1) + t ^ 2 * (m2 * m0 - m1 ^ 2) := fun s t => by
    set c := (s * m2 + t * m1) / m0 with hc
    have i : ∀ k : ℕ, IntervalIntegrable (fun y : ℝ => y ^ k * exp (-(η * y))) volume l r := fun k => Continuous.intervalIntegrable (by fun_prop) _ _
    have nn : 0 ≤ ∫ y in l..r, (s * y ^ 2 + t * y - c) ^ 2 * exp (-(η * y)) := intervalIntegral.integral_nonneg hlr.le fun y _ => by positivity
    have e : ∫ y in l..r, (s * y ^ 2 + t * y - c) ^ 2 * exp (-(η * y)) = s ^ 2 * m4 + 2 * (s * t) * m3 + (t ^ 2 - 2 * s * c) * m2 + (-(2 * t * c)) * m1 + c ^ 2 * m0 := by
      have a : (fun y : ℝ => (s * y ^ 2 + t * y - c) ^ 2 * exp (-(η * y))) = fun y => s ^ 2 * (y ^ 4 * exp (-(η * y))) + 2 * (s * t) * (y ^ 3 * exp (-(η * y))) + (t ^ 2 - 2 * s * c) * (y ^ 2 * exp (-(η * y))) + (-(2 * t * c)) * (y ^ 1 * exp (-(η * y))) + c ^ 2 * (y ^ 0 * exp (-(η * y))) := by
        funext y; ring
      rw [a, intervalIntegral.integral_add (((((i 4).const_mul _).add ((i 3).const_mul _)).add ((i 2).const_mul _)).add ((i 1).const_mul _)) ((i 0).const_mul _),
        intervalIntegral.integral_add ((((i 4).const_mul _).add ((i 3).const_mul _)).add ((i 2).const_mul _)) ((i 1).const_mul _),
        intervalIntegral.integral_add (((i 4).const_mul _).add ((i 3).const_mul _)) ((i 2).const_mul _), intervalIntegral.integral_add ((i 4).const_mul _) ((i 3).const_mul _)]
      simp only [intervalIntegral.integral_const_mul]; rfl
    rw [e] at nn
    have := mul_nonneg nn p0.le
    refine this.trans (le_of_eq ?_)
    have hc' : c * m0 = s * m2 + t * m1 := by rw [hc]; field_simp
    linear_combination (-2 * s * m2 - 2 * t * m1 + c * m0 + (s * m2 + t * m1)) * hc'
  have V : 0 ≤ m2 * m0 - m1 ^ 2 := by have := sq 0 1; linarith
  have key : (m3 * m0 - m2 * m1) ^ 2 ≤ (m4 * m0 - m2 ^ 2) * (m2 * m0 - m1 ^ 2) := by
    rcases V.eq_or_lt with e | V
    · by_cases z : m3 * m0 - m2 * m1 = 0
      · rw [z, ← e]; simp
      · have a := sq 1 (-(m4 * m0 - m2 ^ 2 + 1) / (2 * (m3 * m0 - m2 * m1)))
        have b : 2 * (1 * (-(m4 * m0 - m2 ^ 2 + 1) / (2 * (m3 * m0 - m2 * m1)))) * (m3 * m0 - m2 * m1) = -(m4 * m0 - m2 ^ 2 + 1) := by generalize m3 * m0 - m2 * m1 = C at z ⊢; field_simp
        rw [← e, b] at a; linarith
    · have := sq (m2 * m0 - m1 ^ 2) (-(m3 * m0 - m2 * m1))
      have h : 0 ≤ (m2 * m0 - m1 ^ 2) * ((m4 * m0 - m2 ^ 2) * (m2 * m0 - m1 ^ 2) - (m3 * m0 - m2 * m1) ^ 2) := by linarith
      exact sub_nonneg.mp (nonneg_of_mul_nonneg_right h V)
  have : (m4 * m0 - m2 ^ 2) * (m2 * m0 - m1 ^ 2) ≤ 5 * m2 ^ 2 * (m2 * m0 - m1 ^ 2) := mul_le_mul_of_nonneg_right (by linarith) V
  linarith

end

end Surpyval.TruncatedMoments
