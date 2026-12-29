import Mathlib
import SurpyvalProofs.DirectMomentsOthers

/-!
# One member for each mean and variance: the InverseGaussian and the BirnbaumSaunders

`docs/proofs/direct_moments_and_spacings.rst`, Theorem 7, for the two families that are made from a normal law and square roots.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.DirectMomentsRoots

open Surpyval.DirectMomentsLaws Surpyval.DirectMomentsOne Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit Surpyval.DirectMomentsOthers

/-! ## The BirnbaumSaunders -/

lemma normal_pow (k : ℕ) : Integrable (fun w => w ^ k) (std normal) := by
  rw [std_normal]
  have h := memLp_id_gaussianReal (μ := 0) (v := 1) (k : NNReal)
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp
  · have h2 := (integrable_norm_rpow_iff aestronglyMeasurable_id (by exact_mod_cast hk.ne') (by simp)).2 h
    refine (integrable_norm_iff (by fun_prop)).1 (h2.congr (ae_of_all _ fun w => ?_))
    simp

/-- The mean square and the mean fourth power of a standard normal law. -/
lemma normal_two : ∫ w, w ^ 2 ∂std normal = 1 := by
  have h := std_normal_moments
  have h1 := h.var
  have := h.prob
  rw [variance_eq_sub h.finite, show (∫ x, id x ∂std normal) = 0 from h.mean] at h1
  simpa using h1

lemma normal_four : ∫ w, w ^ 4 ∂std normal = 3 := by
  -- the fourth slope at 0 of the mean of `exp (s U)`
  have hset : integrableExpSet id (std normal) = univ := by
    ext s; simp only [integrableExpSet, mem_univ, iff_true]; exact (normal_mgf s).1
  have h := iteratedDeriv_mgf_zero (X := id) (μ := std normal) (by rw [hset]; simp) 4
  have e0 : mgf id (std normal) = fun s => exp (s ^ 2 / 2) := funext fun s => (normal_mgf s).2
  have d0 : ∀ s : ℝ, HasDerivAt (fun s => exp (s ^ 2 / 2)) (s * exp (s ^ 2 / 2)) s := fun s =>
    ((((hasDerivAt_id s).pow 2).div_const 2).exp).congr_deriv (by simp; ring)
  have step : ∀ (p p' : ℝ → ℝ), (∀ s, HasDerivAt p (p' s) s) →
      deriv (fun s => p s * exp (s ^ 2 / 2)) = fun s => (p' s + s * p s) * exp (s ^ 2 / 2) := fun p p' hp =>
    funext fun s => (((hp s).mul (d0 s)).congr_deriv (by ring)).deriv
  have d1 : deriv (fun s : ℝ => exp (s ^ 2 / 2)) = fun s => s * exp (s ^ 2 / 2) := funext fun s => (d0 s).deriv
  have d2 := step (fun s => s) (fun _ => 1) hasDerivAt_id
  have d3 := step (fun s => 1 + s * s) (fun s => 2 * s) fun s =>
    (((hasDerivAt_id s).mul (hasDerivAt_id s)).const_add 1).congr_deriv (by simp; ring)
  have d4 := step (fun s => 2 * s + s * (1 + s * s)) (fun s => 3 + 3 * s ^ 2) fun s =>
    (((hasDerivAt_id s).const_mul 2).add ((hasDerivAt_id s).mul (((hasDerivAt_id s).mul (hasDerivAt_id s)).const_add 1))).congr_deriv
      (by simp; ring)
  rw [e0, iteratedDeriv_succ, iteratedDeriv_succ, iteratedDeriv_succ, iteratedDeriv_one, d1, d2, d3, d4] at h
  simpa using h.symm

lemma normal_odd {g : ℝ → ℝ} (hg : ∀ w, g (-w) = -g w) : ∫ w, g w ∂std normal = 0 := by
  have h := integral_neg_eq_self (fun w => normal.phi w * g w) volume
  have e : ∀ w, normal.phi (-w) = normal.phi w := fun w => by simp [Law.phi, normal]
  simp only [e, hg, mul_neg, integral_neg] at h
  rw [integral_std]; linarith

/-- The age at which a BirnbaumSaunders has the standard value `w`: `β (α w / 2 + √((α w / 2)² + 1))²` (`qf` of the package). -/
noncomputable def bsAge (a b w : ℝ) : ℝ := b * (a * w / 2 + √((a * w / 2) ^ 2 + 1)) ^ 2

lemma bs_meas (a b : ℝ) : Measurable (bsAge a b) := by unfold bsAge; fun_prop

/-- The law of a BirnbaumSaunders. -/
noncomputable def birnbaumSaunders (a b : ℝ) : Measure ℝ := (std normal).map (bsAge a b)

/-- Its distribution function is that of the package: the normal's at `(x - β) / (α √(x β))`. -/
lemma birnbaum_saunders_ff {a b x : ℝ} (ha : 0 < a) (hb : 0 < b) (hx : 0 < x) :
    (birnbaumSaunders a b).real (Iic x) = normal.F ((x - b) / (a * √(x * b))) := by
  have e : bsAge a b ⁻¹' Iic x = Iic ((x - b) / (a * √(x * b))) := by
    ext w
    simp only [mem_preimage, mem_Iic, bsAge]
    set y := a * w / 2 with hy
    have hr : 0 < y + √(y ^ 2 + 1) := by
      have : |y| < √(y ^ 2 + 1) := by rw [← sqrt_sq_eq_abs]; exact sqrt_lt_sqrt (sq_nonneg _) (by linarith)
      linarith [neg_abs_le y]
    have hsq := sq_sqrt (show 0 ≤ y ^ 2 + 1 by positivity)
    set r := √(x / b) with hrd
    have hr0 : 0 < r := sqrt_pos.2 (by positivity)
    have hrs : r ^ 2 = x / b := sq_sqrt (by positivity)
    -- `u² ≤ x / b` is `u ≤ r`, and that is `2 y = u - 1 / u ≤ r - 1 / r`
    have h1 : b * (y + √(y ^ 2 + 1)) ^ 2 ≤ x ↔ y + √(y ^ 2 + 1) ≤ r := by
      rw [← le_div_iff₀' hb, ← hrs]
      exact pow_le_pow_iff_left₀ hr.le hr0.le two_ne_zero
    have h2 : y + √(y ^ 2 + 1) ≤ r ↔ 2 * y ≤ r - 1 / r := by
      constructor
      · intro h
        have hi : (y + √(y ^ 2 + 1)) * (√(y ^ 2 + 1) - y) = 1 := by ring_nf; ring_nf at hsq; linarith
        have : 1 / r ≤ √(y ^ 2 + 1) - y := by
          rw [div_le_iff₀ hr0]
          have hp : 0 < √(y ^ 2 + 1) - y := by by_contra hc; nlinarith
          nlinarith
        linarith
      · intro h
        have h3 : √(y ^ 2 + 1) ≤ r - y := by
          have h5 : 1 ≤ r ^ 2 - 2 * y * r := by
            have := mul_le_mul_of_nonneg_right h hr0.le
            rw [sub_mul, one_div_mul_cancel hr0.ne'] at this; nlinarith
          have h4 : 0 ≤ r - y := by
            by_contra hc
            have : r < y := by linarith
            nlinarith
          rw [sqrt_le_left h4]; nlinarith
        linarith
    have h3 : r - 1 / r = (x - b) / √(x * b) := by
      have e1 : √(x * b) = r * b := by
        rw [hrd, sqrt_div hx.le, sqrt_mul hx.le]
        have := mul_self_sqrt hb.le
        have : √b ≠ 0 := (sqrt_pos.2 hb).ne'
        field_simp; nlinarith
      rw [e1, sub_eq_iff_eq_add]
      have : x = r ^ 2 * b := by rw [hrs]; field_simp
      rw [this]; field_simp; ring
    have h4 : (x - b) / (a * √(x * b)) = (x - b) / √(x * b) / a := by rw [div_div, mul_comm a]
    rw [h1, h2, h3, hy, show 2 * (a * w / 2) = w * a by ring, h4, le_div_iff₀ ha]
  rw [birnbaumSaunders, map_measureReal_apply (bs_meas a b) measurableSet_Iic, e, Law.F, measureReal_def, std,
    withDensity_apply _ measurableSet_Iic, ← ofReal_integral_eq_lintegral_ofReal normal.integrable_phi.integrableOn
      (ae_of_all _ fun w => (normal.phi_pos w).le)]
  exact ENNReal.toReal_ofReal (normal.F_nonneg _)

lemma bs_moments (a b : ℝ) : Moments (birnbaumSaunders a b) (b * (1 + a ^ 2 / 2)) (b ^ 2 * (a ^ 2 * (1 + 5 * a ^ 2 / 4))) := by
  let q : ℝ → ℝ := fun w => √((a * w / 2) ^ 2 + 1)
  have hq : ∀ w, q w ^ 2 = (a * w / 2) ^ 2 + 1 := fun w => sq_sqrt (by positivity)
  have hqn : ∀ w, q (-w) = q w := fun w => by simp only [q]; congr 1; ring
  -- the even part and the odd part
  have e1 : ∀ w, bsAge a b w = b * (1 + a ^ 2 / 2 * w ^ 2) + b * a * (w * q w) := fun w => by
    have := hq w
    change b * (a * w / 2 + q w) ^ 2 = _
    linear_combination b * this
  have e2 : ∀ w, bsAge a b w ^ 2 = b ^ 2 * (1 + 2 * a ^ 2 * w ^ 2 + a ^ 4 / 2 * w ^ 4) + b ^ 2 * (2 * a * (w * q w) + a ^ 3 * (w ^ 3 * q w)) := fun w => by
    have := hq w
    rw [e1]; linear_combination (b ^ 2 * a ^ 2 * w ^ 2) * this
  have cq : Continuous q := by simp only [q]; fun_prop
  have hql : ∀ w, |q w| ≤ 1 + (a * w / 2) ^ 2 := fun w => by
    rw [abs_of_nonneg (sqrt_nonneg _)]
    exact sqrt_le_iff.2 ⟨by positivity, by nlinarith [sq_nonneg (a * w / 2)]⟩
  have hpr : IsProbabilityMeasure (std normal) := inferInstance
  have i1 : Integrable (fun w => w * q w) (std normal) := by
    refine Integrable.mono' (((normal_pow 2).const_mul (1 + a ^ 2 / 4)).add (((normal_pow 4).const_mul (a ^ 2 / 4)).add (integrable_const 1)))
      (by fun_prop) (ae_of_all _ fun w => ?_)
    simp only [Pi.add_apply, norm_eq_abs, abs_mul]
    have h1 := hql w
    have h2 : |w| ≤ 1 + w ^ 2 := abs_le_of_sq_le_sq' (by nlinarith [sq_nonneg w, sq_nonneg (w ^ 2)]) (by positivity) |> abs_le.2
    calc |w| * |q w| ≤ (1 + w ^ 2) * (1 + (a * w / 2) ^ 2) := by gcongr
      _ = _ := by ring
  have i3 : Integrable (fun w => w ^ 3 * q w) (std normal) := by
    refine Integrable.mono' (((normal_pow 2).add (normal_pow 4)).add (((normal_pow 4).const_mul (a ^ 2 / 4)).add ((normal_pow 6).const_mul (a ^ 2 / 4))))
      (by fun_prop) (ae_of_all _ fun w => ?_)
    simp only [Pi.add_apply, norm_eq_abs, abs_mul]
    have h1 := hql w
    have h2 : |w ^ 3| ≤ w ^ 2 + w ^ 4 := by
      rw [abs_le]; constructor <;> nlinarith [sq_nonneg (w * (w + 1)), sq_nonneg (w * (w - 1)), sq_nonneg w, sq_nonneg (w ^ 2)]
    calc |w ^ 3| * |q w| ≤ (w ^ 2 + w ^ 4) * (1 + (a * w / 2) ^ 2) := by gcongr
      _ = _ := by ring
  have o1 : ∫ w, w * q w ∂std normal = 0 := normal_odd fun w => by rw [hqn]; ring
  have o3 : ∫ w, w ^ 3 * q w ∂std normal = 0 := normal_odd fun w => by rw [hqn]; ring
  have j1 : Integrable (fun w => b * (1 + a ^ 2 / 2 * w ^ 2)) (std normal) := ((integrable_const 1).add ((normal_pow 2).const_mul _)).const_mul b
  have j2 : Integrable (fun w => b ^ 2 * (1 + 2 * a ^ 2 * w ^ 2 + a ^ 4 / 2 * w ^ 4)) (std normal) :=
    (((integrable_const 1).add ((normal_pow 2).const_mul _)).add ((normal_pow 4).const_mul _)).const_mul _
  have j3 : Integrable (fun w => 1 + 2 * a ^ 2 * w ^ 2) (std normal) := (integrable_const 1).add ((normal_pow 2).const_mul _)
  have k2 : Integrable (fun w => b ^ 2 * (2 * a * (w * q w) + a ^ 3 * (w ^ 3 * q w))) (std normal) :=
    ((i1.const_mul _).add (i3.const_mul _)).const_mul _
  have hm := bs_meas a b
  have hL : MemLp (bsAge a b) 2 (std normal) := by
    rw [memLp_two_iff_integrable_sq hm.aestronglyMeasurable]
    simp only [e2]; exact j2.add k2
  have mean : ∫ x, x ∂birnbaumSaunders a b = b * (1 + a ^ 2 / 2) := by
    rw [birnbaumSaunders, integral_map (f := fun x => x) hm.aemeasurable aestronglyMeasurable_id]
    simp only [e1]
    rw [integral_add j1 (i1.const_mul _), integral_const_mul, integral_const_mul, o1,
      integral_add (integrable_const 1) ((normal_pow 2).const_mul _), integral_const_mul, normal_two]
    simp
  have hL' : MemLp id 2 (birnbaumSaunders a b) := by
    rw [birnbaumSaunders, memLp_map_measure_iff aestronglyMeasurable_id hm.aemeasurable]; exact hL
  have hp : IsProbabilityMeasure (birnbaumSaunders a b) := by unfold birnbaumSaunders; infer_instance
  refine ⟨hp, hL', mean, ?_⟩
  rw [variance_eq_sub hL']
  have : ∫ x, x ^ 2 ∂birnbaumSaunders a b = b ^ 2 * (1 + 2 * a ^ 2 + a ^ 4 / 2 * 3) := by
    rw [birnbaumSaunders, integral_map hm.aemeasurable (by fun_prop)]
    simp only [e2]
    rw [integral_add j2 k2, integral_const_mul, integral_const_mul, integral_add (i1.const_mul _) (i3.const_mul _), integral_const_mul,
      integral_const_mul, o1, o3,
      integral_add j3 ((normal_pow 4).const_mul _),
      integral_add (integrable_const 1) ((normal_pow 2).const_mul _), integral_const_mul, integral_const_mul, normal_two, normal_four]
    simp
  simp only [id, Pi.pow_apply]
  rw [this, mean]; ring

/-- **Theorem 7** of direct_moments_and_spacings.rst for the BirnbaumSaunders, with the first of its two forms of `α²`; `c = v / m²` is below 5. -/
theorem birnbaum_saunders_one_member : OneMember (fun t : ℝ × ℝ => birnbaumSaunders t.1 t.2) (fun t => 0 < t.1 ∧ 0 < t.2)
    (fun m v => 0 < m ∧ v / m ^ 2 < 5)
    (fun m v => (√(2 * (v / m ^ 2) / (1 - v / m ^ 2 + √(1 + 3 * (v / m ^ 2)))),
      m / (1 + 2 * (v / m ^ 2) / (1 - v / m ^ 2 + √(1 + 3 * (v / m ^ 2))) / 2))) := by
  refine one_member (fun t => t.2 * (1 + t.1 ^ 2 / 2)) (fun t => t.2 ^ 2 * (t.1 ^ 2 * (1 + 5 * t.1 ^ 2 / 4))) (fun t _ => bs_moments t.1 t.2) ?_ ?_
  · rintro ⟨a, b⟩ ⟨ha, hb⟩ -
    simp only at ha hb ⊢
    have hc : b ^ 2 * (a ^ 2 * (1 + 5 * a ^ 2 / 4)) / (b * (1 + a ^ 2 / 2)) ^ 2 = a ^ 2 * (1 + 5 * a ^ 2 / 4) / (1 + a ^ 2 / 2) ^ 2 := by field_simp
    rw [hc]
    set A := a ^ 2 with hA
    have hA0 : 0 < A := by positivity
    have hr : √(1 + 3 * (A * (1 + 5 * A / 4) / (1 + A / 2) ^ 2)) = (1 + 2 * A) / (1 + A / 2) := by
      rw [show 1 + 3 * (A * (1 + 5 * A / 4) / (1 + A / 2) ^ 2) = ((1 + 2 * A) / (1 + A / 2)) ^ 2 by field_simp; ring, sqrt_sq (by positivity)]
    have hs : 2 * (A * (1 + 5 * A / 4) / (1 + A / 2) ^ 2) / (1 - A * (1 + 5 * A / 4) / (1 + A / 2) ^ 2 + (1 + 2 * A) / (1 + A / 2)) = A := by
      have h1 : 1 - A * (1 + 5 * A / 4) / (1 + A / 2) ^ 2 + (1 + 2 * A) / (1 + A / 2) = 2 * (1 + 5 * A / 4) / (1 + A / 2) ^ 2 := by field_simp; ring
      rw [h1]; field_simp
    rw [hr, hs, hA, sqrt_sq ha.le]
    refine ⟨⟨by positivity, ?_⟩, ?_⟩
    · rw [div_lt_iff₀ (by positivity)]; nlinarith
    · ext
      · rfl
      · simp only; field_simp
  · rintro m v hv ⟨hm, h5⟩
    set c := v / m ^ 2 with hc
    have hc0 : 0 < c := by positivity
    set r := √(1 + 3 * c) with hr
    have hr2 : r ^ 2 = 1 + 3 * c := sq_sqrt (by positivity)
    have hr0 : 0 < r := sqrt_pos.2 (by positivity)
    have hd : 0 < 1 - c + r := by
      by_contra h
      have h1 : r ≤ c - 1 := by linarith
      nlinarith
    set A := 2 * c / (1 - c + r) with hA
    have hA0 : 0 < A := by positivity
    have root : A * (1 + 5 * A / 4) = c * (1 + A / 2) ^ 2 := by
      have : A * (1 - c + r) = 2 * c := by rw [hA]; field_simp
      have hquad : (5 - c) / 4 * A ^ 2 + (1 - c) * A - c = 0 := by
        rw [hA]; field_simp; nlinarith
      nlinarith
    simp only
    rw [sq_sqrt hA0.le]
    refine ⟨⟨sqrt_pos.2 hA0, by positivity⟩, by field_simp, ?_⟩
    rw [root, div_pow, hc]; field_simp

/-- The second of its two forms of `α²`, for `c > 1`. -/
theorem birnbaum_saunders_other_form {c : ℝ} (hc : 0 < c) (h5 : c < 5) :
    2 * (c - 1 + √(1 + 3 * c)) / (5 - c) = 2 * c / (1 - c + √(1 + 3 * c)) := by
  have hr2 : √(1 + 3 * c) ^ 2 = 1 + 3 * c := sq_sqrt (by positivity)
  have hr0 : 0 < √(1 + 3 * c) := sqrt_pos.2 (by positivity)
  have hd : 0 < 1 - c + √(1 + 3 * c) := by
    by_contra h
    have h1 : √(1 + 3 * c) ≤ c - 1 := by linarith
    nlinarith
  rw [div_eq_div_iff (by linarith) hd.ne']
  linear_combination 2 * hr2

/-! ## The InverseGaussian -/

/-- What is the slope of `W` and not below 0, over the ages above 0. -/
lemma total {W w : ℝ → ℝ} (hW : ∀ x, 0 < x → HasDerivAt W (w x) x) (h0 : ∀ x, 0 < x → 0 ≤ w x) {l0 l1 : ℝ}
    (t0 : Tendsto W (𝓝[>] 0) (𝓝 l0)) (t1 : Tendsto W atTop (𝓝 l1)) : IntegrableOn w (Ioi 0) ∧ ∫ x in Ioi (0 : ℝ), w x = l1 - l0 := by
  have im : exp '' univ = Ioi 0 := by rw [image_univ, range_exp]
  have hd : ∀ u ∈ (univ : Set ℝ), HasDerivWithinAt exp (exp u) univ u := fun u _ => (hasDerivAt_exp u).hasDerivWithinAt
  have hW' : ∀ u, HasDerivAt (fun u => W (exp u)) (exp u * w (exp u)) u := fun u =>
    ((hW _ (exp_pos u)).comp u (hasDerivAt_exp u)).congr_deriv (mul_comm _ _)
  have hp : ∀ u, 0 ≤ exp u * w (exp u) := fun u => mul_nonneg (exp_pos u).le (h0 _ (exp_pos u))
  have l0' : Tendsto (fun u => W (exp u)) atBot (𝓝 l0) := t0.comp tendsto_exp_atBot_nhdsGT
  have l1' : Tendsto (fun u => W (exp u)) atTop (𝓝 l1) := t1.comp tendsto_exp_atTop
  have hi : Integrable (fun u => exp u * w (exp u)) := by
    rw [← integrableOn_univ, ← Iic_union_Ioi (a := (0 : ℝ))]
    exact (Law.integrable_left hW' hp l0' 0).union (integrableOn_Ioi_deriv_of_nonneg' (fun u _ => hW' u) (fun u _ => hp u) l1')
  have e : ∀ u, |exp u| • w (exp u) = exp u * w (exp u) := fun u => by rw [abs_of_pos (exp_pos u), smul_eq_mul]
  constructor
  · rw [← im, integrableOn_image_iff_integrableOn_abs_deriv_smul MeasurableSet.univ hd exp_injective.injOn, integrableOn_univ]
    simpa only [e] using hi
  · rw [← im, integral_image_eq_integral_abs_deriv_smul MeasurableSet.univ hd exp_injective.injOn, setIntegral_univ]
    simp only [e]
    exact integral_of_hasDerivAt_of_tendsto hW' hi l0' l1'

/-- The density of an InverseGaussian. -/
noncomputable def inverseGaussianDf (mu lam x : ℝ) : ℝ := √(lam / (2 * π * x ^ 3)) * exp (-(lam * (x - mu) ^ 2) / (2 * mu ^ 2 * x))

section InverseGaussian

variable {mu lam : ℝ}

/-- The two places of the normal law. -/
noncomputable def up (mu lam x : ℝ) : ℝ := √lam * (√x / mu - 1 / √x)
noncomputable def down (mu lam x : ℝ) : ℝ := -(√lam * (√x / mu + 1 / √x))

lemma up_slope (hm : 0 < mu) {x : ℝ} (hx : 0 < x) : HasDerivAt (up mu lam) (√lam * (1 / (2 * √x) / mu + 1 / (2 * √x * x))) x := by
  have hr := sqrt_pos.2 hx
  have h := hasDerivAt_sqrt hx.ne'
  refine (((h.div_const mu).sub ((hasDerivAt_const x (1 : ℝ)).div h hr.ne')).const_mul (√lam)).congr_deriv ?_
  rw [sq_sqrt hx.le]; field_simp; ring

lemma down_slope (hm : 0 < mu) {x : ℝ} (hx : 0 < x) : HasDerivAt (down mu lam) (-(√lam * (1 / (2 * √x) / mu - 1 / (2 * √x * x)))) x := by
  have hr := sqrt_pos.2 hx
  have h := hasDerivAt_sqrt hx.ne'
  refine (((h.div_const mu).add ((hasDerivAt_const x (1 : ℝ)).div h hr.ne')).const_mul (√lam)).neg.congr_deriv ?_
  rw [sq_sqrt hx.le]; field_simp; ring

lemma phi_down (hm : 0 < mu) (hl : 0 < lam) {x : ℝ} (hx : 0 < x) :
    exp (2 * lam / mu) * normal.phi (down mu lam x) = normal.phi (up mu lam x) := by
  have hr := sqrt_pos.2 hx
  have hsq := sq_sqrt hx.le
  have hlq := sq_sqrt hl.le
  simp only [Law.phi, normal, up, down]
  rw [← exp_add]
  congr 1
  rw [neg_sq, mul_pow, mul_pow, hlq]
  field_simp
  ring

lemma density_eq (hm : 0 < mu) (hl : 0 < lam) {x : ℝ} (hx : 0 < x) :
    inverseGaussianDf mu lam x = normal.phi (up mu lam x) * √lam / (√x * x) := by
  have hr := sqrt_pos.2 hx
  have hsq := sq_sqrt hx.le
  have hlq := sq_sqrt hl.le
  have h2 : 0 < √(2 * π) := by positivity
  have e1 : √(lam / (2 * π * x ^ 3)) = √lam / (√(2 * π) * (√x * x)) := by
    rw [sqrt_div hl.le, sqrt_mul (by positivity), show x ^ 3 = x * x ^ 2 by ring, sqrt_mul hx.le, sqrt_sq hx.le]
  have e2 : normal.phi (up mu lam x) = exp (-(lam * (x - mu) ^ 2) / (2 * mu ^ 2 * x)) / √(2 * π) := by
    simp only [Law.phi, normal, up]
    rw [exp_sub, exp_log h2, mul_pow, hlq]
    congr 2
    have : (√x / mu - 1 / √x) ^ 2 = (x - mu) ^ 2 / (mu ^ 2 * x) := by
      rw [show √x / mu - 1 / √x = (√x ^ 2 - mu) / (mu * √x) by field_simp, hsq, div_pow, mul_pow, hsq]
    rw [this]; field_simp
  rw [inverseGaussianDf, e1, e2]; field_simp

lemma tendsto_F_top : Tendsto normal.F atTop (𝓝 1) := by
  have h := normal.mirror.tendsto_F.comp tendsto_neg_atTop_atBot
  have := h.const_sub 1
  rw [sub_zero] at this
  refine this.congr fun w => ?_
  simp only [Function.comp]
  rw [← normal.S_eq]; linarith [normal.F_add_S w]

lemma up_zero (hl : 0 < lam) (hm : 0 < mu) : Tendsto (up mu lam) (𝓝[>] 0) atBot := by
  have h1 : Tendsto (fun x : ℝ => √x) (𝓝[>] 0) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.2 ⟨?_, by filter_upwards [self_mem_nhdsWithin] with x hx using sqrt_pos.2 hx⟩
    simpa using (continuous_sqrt.tendsto 0).mono_left nhdsWithin_le_nhds
  have h2 : Tendsto (fun x : ℝ => √x / mu) (𝓝[>] 0) (𝓝 0) := by simpa using (h1.mono_right nhdsWithin_le_nhds).div_const mu
  have h3 : Tendsto (fun x : ℝ => (√x)⁻¹) (𝓝[>] 0) atTop := tendsto_inv_nhdsGT_zero.comp h1
  have := (h2.add_atBot (tendsto_neg_atTop_atBot.comp h3)).const_mul_atBot (sqrt_pos.2 hl)
  refine this.congr fun x => ?_
  simp only [Function.comp, up, one_div, sub_eq_add_neg]

lemma down_zero (hl : 0 < lam) (hm : 0 < mu) : Tendsto (down mu lam) (𝓝[>] 0) atBot := by
  refine tendsto_atBot_mono' _ ?_ (up_zero (mu := mu) hl hm)
  filter_upwards [self_mem_nhdsWithin] with x hx
  have hr := sqrt_pos.2 (mem_Ioi.1 hx)
  have hl' := sqrt_pos.2 hl
  have : 0 < √lam * (√x / mu) := by positivity
  simp only [up, down]; nlinarith

lemma up_top (hl : 0 < lam) (hm : 0 < mu) : Tendsto (up mu lam) atTop atTop := by
  have h2 : Tendsto (fun x : ℝ => √x / mu) atTop atTop := tendsto_sqrt_atTop.atTop_div_const hm
  have h3 : Tendsto (fun x : ℝ => -(√x)⁻¹) atTop (𝓝 0) := by simpa using (tendsto_inv_atTop_zero.comp tendsto_sqrt_atTop).neg
  have := (h2.atTop_add h3).const_mul_atTop (sqrt_pos.2 hl)
  refine this.congr fun x => ?_
  simp only [up, one_div, sub_eq_add_neg]

lemma down_top (hl : 0 < lam) (hm : 0 < mu) : Tendsto (down mu lam) atTop atBot := by
  have := tendsto_neg_atTop_atBot.comp (up_top (mu := mu) hl hm)
  refine tendsto_atBot_mono' _ ?_ this
  filter_upwards [eventually_gt_atTop 0] with x hx
  have hr := sqrt_pos.2 hx
  have hl' := sqrt_pos.2 hl
  have : 0 < √lam * (1 / √x) := by positivity
  simp only [Function.comp, up, down]; nlinarith

/-- The distribution function, and what the mean has up to an age. -/
noncomputable def W0 (mu lam x : ℝ) : ℝ := normal.F (up mu lam x) + exp (2 * lam / mu) * normal.F (down mu lam x)
noncomputable def W1 (mu lam x : ℝ) : ℝ := mu * (normal.F (up mu lam x) - exp (2 * lam / mu) * normal.F (down mu lam x))

lemma W0_slope (hm : 0 < mu) (hl : 0 < lam) {x : ℝ} (hx : 0 < x) : HasDerivAt (W0 mu lam) (inverseGaussianDf mu lam x) x := by
  have hr := sqrt_pos.2 hx
  refine (((normal.hasDerivAt_F _).comp x (up_slope hm hx)).add (((normal.hasDerivAt_F _).comp x (down_slope hm hx)).const_mul _)).congr_deriv ?_
  rw [density_eq hm hl hx]
  have k : ∀ s, exp (2 * lam / mu) * (normal.phi (down mu lam x) * s) = normal.phi (up mu lam x) * s := fun s => by
    rw [← mul_assoc, phi_down hm hl hx]
  rw [k]; field_simp; ring

lemma W1_slope (hm : 0 < mu) (hl : 0 < lam) {x : ℝ} (hx : 0 < x) : HasDerivAt (W1 mu lam) (x * inverseGaussianDf mu lam x) x := by
  have hr := sqrt_pos.2 hx
  refine ((((normal.hasDerivAt_F _).comp x (up_slope hm hx)).sub (((normal.hasDerivAt_F _).comp x (down_slope hm hx)).const_mul _)).const_mul mu).congr_deriv ?_
  rw [density_eq hm hl hx]
  have k : ∀ s, exp (2 * lam / mu) * (normal.phi (down mu lam x) * s) = normal.phi (up mu lam x) * s := fun s => by
    rw [← mul_assoc, phi_down hm hl hx]
  rw [k]; field_simp; ring

/-- The same for the mean square. -/
noncomputable def W2 (mu lam x : ℝ) : ℝ :=
  2 * mu ^ 2 / lam * (W1 mu lam x / 2 + lam / 2 * W0 mu lam x - normal.phi (up mu lam x) * √lam * √x)

lemma W2_slope (hm : 0 < mu) (hl : 0 < lam) {x : ℝ} (hx : 0 < x) : HasDerivAt (W2 mu lam) (x ^ 2 * inverseGaussianDf mu lam x) x := by
  have hr := sqrt_pos.2 hx
  have hsq := sq_sqrt hx.le
  have hlq := sq_sqrt hl.le
  refine ((((W1_slope hm hl hx).div_const 2).add ((W0_slope hm hl hx).const_mul (lam / 2))).sub
    ((((normal.hasDerivAt_phi _).comp x (up_slope hm hx)).mul_const (√lam)).mul (hasDerivAt_sqrt hx.ne'))).const_mul (2 * mu ^ 2 / lam) |>.congr_deriv ?_
  rw [density_eq hm hl hx]
  have e1 : normal.h1 (up mu lam x) = -(√lam * (√x / mu - 1 / √x)) := rfl
  simp only [Function.comp, e1]
  generalize normal.phi (up mu lam x) = f
  have hl' := sqrt_pos.2 hl
  generalize √x = r at *
  generalize √lam = L at *
  subst hsq hlq
  field_simp
  ring

/-- What is taken off goes away on both sides. -/
lemma rest_zero (hl : 0 < lam) (hm : 0 < mu) : Tendsto (fun x => normal.phi (up mu lam x) * √lam * √x) (𝓝[>] 0) (𝓝 0) := by
  have h1 : Tendsto (fun x : ℝ => exp (normal.h 0) * √lam * √x) (𝓝[>] 0) (𝓝 0) := by
    have : Tendsto (fun x : ℝ => √x) (𝓝[>] 0) (𝓝 0) := by simpa using (continuous_sqrt.tendsto 0).mono_left nhdsWithin_le_nhds
    simpa using this.const_mul (exp (normal.h 0) * √lam)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h1 (fun x => ?_) (fun x => ?_)
  · have := normal.phi_pos (up mu lam x); positivity
  · have : normal.phi (up mu lam x) ≤ exp (normal.h 0) := by
      refine exp_le_exp.2 ?_
      have h := normal.tangent 0 (up mu lam x)
      rw [show normal.h1 0 = 0 by simp [normal], zero_mul, add_zero] at h
      exact h
    simp only; gcongr

lemma rest_top (hl : 0 < lam) (hm : 0 < mu) : Tendsto (fun x => normal.phi (up mu lam x) * √lam * √x) atTop (𝓝 0) := by
  have hl' := sqrt_pos.2 hl
  set C := exp (normal.h 1 + 1) with hC
  have h1 : ∀ w, normal.phi w ≤ C * exp (-w) := fun w => by
    rw [hC, ← exp_add]
    refine exp_le_exp.2 ?_
    have h := normal.tangent 1 w
    rw [show normal.h1 1 = -1 from rfl] at h
    linarith
  have h2 : Tendsto (fun w : ℝ => C * mu * (w * exp (-w)) + C * √lam * mu * exp (-w)) atTop (𝓝 0) := by
    have a1 := (tendsto_pow_mul_exp_neg_atTop_nhds_zero 1).const_mul (C * mu)
    have a2 := tendsto_exp_neg_atTop_nhds_zero.const_mul (C * √lam * mu)
    simpa using a1.add a2
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (h2.comp (up_top (mu := mu) hl hm)) ?_ ?_
  · exact Eventually.of_forall fun x => by have := normal.phi_pos (up mu lam x); positivity
  · filter_upwards [eventually_ge_atTop 1] with x hx
    have hr : 1 ≤ √x := one_le_sqrt.2 hx
    have h3 : √lam * √x ≤ mu * up mu lam x + √lam * mu := by
      have : 1 / √x ≤ 1 := (div_le_one (by linarith)).2 hr
      have e : mu * up mu lam x = √lam * √x - √lam * mu * (1 / √x) := by unfold up; field_simp
      rw [e]
      have := mul_le_mul_of_nonneg_left this (by positivity : 0 ≤ √lam * mu)
      linarith
    simp only [Function.comp]
    calc normal.phi (up mu lam x) * √lam * √x = normal.phi (up mu lam x) * (√lam * √x) := by ring
      _ ≤ C * exp (-up mu lam x) * (√lam * √x) := by gcongr; exact h1 _
      _ ≤ C * exp (-up mu lam x) * (mu * up mu lam x + √lam * mu) := by gcongr
      _ = _ := by ring

lemma inverse_gaussian_moments (hm : 0 < mu) (hl : 0 < lam) : Moments (dens (Ioi 0) (inverseGaussianDf mu lam)) mu (mu ^ 3 / lam) := by
  have f0 : ∀ x, 0 ≤ inverseGaussianDf mu lam x := fun x => by unfold inverseGaussianDf; positivity
  have a0 := normal.tendsto_F.comp (up_zero (mu := mu) hl hm)
  have b0 := (normal.tendsto_F.comp (down_zero (mu := mu) hl hm)).const_mul (exp (2 * lam / mu))
  have a1 := tendsto_F_top.comp (up_top (mu := mu) hl hm)
  have b1 := (normal.tendsto_F.comp (down_top (mu := mu) hl hm)).const_mul (exp (2 * lam / mu))
  rw [mul_zero] at b0 b1
  have t00 : Tendsto (W0 mu lam) (𝓝[>] 0) (𝓝 0) := by
    have h := a0.add b0; rw [add_zero] at h; exact h
  have t01 : Tendsto (W0 mu lam) atTop (𝓝 1) := by
    have h := a1.add b1; rw [add_zero] at h; exact h
  have t10 : Tendsto (W1 mu lam) (𝓝[>] 0) (𝓝 0) := by
    have h := (a0.sub b0).const_mul mu; rw [sub_zero, mul_zero] at h; exact h
  have t11 : Tendsto (W1 mu lam) atTop (𝓝 mu) := by
    have h := (a1.sub b1).const_mul mu; rw [sub_zero, mul_one] at h; exact h
  have t20 : Tendsto (W2 mu lam) (𝓝[>] 0) (𝓝 0) := by
    have h := (((t10.div_const 2).add (t00.const_mul (lam / 2))).sub (rest_zero hl hm)).const_mul (2 * mu ^ 2 / lam)
    simp only [zero_div, mul_zero, add_zero, sub_zero] at h
    exact h
  have t21 : Tendsto (W2 mu lam) atTop (𝓝 (2 * mu ^ 2 / lam * (mu / 2 + lam / 2 * 1 - 0))) :=
    (((t11.div_const 2).add (t01.const_mul (lam / 2))).sub (rest_top hl hm)).const_mul (2 * mu ^ 2 / lam)
  have k0 := total (fun x hx => W0_slope hm hl hx) (fun x _ => f0 x) t00 t01
  have k1 := total (fun x hx => W1_slope hm hl hx) (fun x hx => mul_nonneg hx.le (f0 x)) t10 t11
  have k2 := total (fun x hx => W2_slope hm hl hx) (fun x _ => mul_nonneg (sq_nonneg x) (f0 x)) t20 t21
  have := moments_dens measurableSet_Ioi (by unfold inverseGaussianDf; fun_prop) (fun x _ => f0 x) k0.1 (by simpa using k0.2) k1.2 k2.1 k2.2
  rwa [sub_zero, show 2 * mu ^ 2 / lam * (mu / 2 + lam / 2 * 1 - 0) - 0 - mu ^ 2 = mu ^ 3 / lam by field_simp; ring] at this

/-- **Theorem 7** of direct_moments_and_spacings.rst for the InverseGaussian. -/
theorem inverse_gaussian_one_member : OneMember (fun t : ℝ × ℝ => dens (Ioi 0) (inverseGaussianDf t.1 t.2)) (fun t => 0 < t.1 ∧ 0 < t.2)
    (fun m _ => 0 < m) (fun m v => (m, m / (v / m ^ 2))) := by
  refine one_member (fun t => t.1) (fun t => t.1 ^ 3 / t.2) (fun t ht => inverse_gaussian_moments ht.1 ht.2) ?_ ?_
  · rintro ⟨mu, lam⟩ ⟨hm, hl⟩ -
    simp only at hm hl ⊢
    refine ⟨hm, ?_⟩
    ext
    · rfl
    · simp only; field_simp
  · intro m v hv hm
    exact ⟨⟨hm, by positivity⟩, rfl, by simp only; field_simp⟩

end InverseGaussian

end Surpyval.DirectMomentsRoots

#print axioms Surpyval.DirectMomentsRoots.birnbaum_saunders_one_member
#print axioms Surpyval.DirectMomentsRoots.birnbaum_saunders_other_form
#print axioms Surpyval.DirectMomentsRoots.inverse_gaussian_one_member
