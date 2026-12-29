import SurpyvalProofs.TruncatedRegressionsNormalRows
import SurpyvalProofs.TruncatedRegressionsSmallest

/-!
# The normal law in a window without an upper end: ceilings by the hazard

Lemmas 12 and 13 of `docs/proofs/truncated_regressions.rst`. They are for units whose `I_se` can be infinite at a corner with `q = 0`. `hazN` is the hazard `h` of the standard normal, and `hazSlope` its slope `h'`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

/-- `h'`. -/
noncomputable def hazSlope (z : ℝ) : ℝ := hazN z * (hazN z - z)

variable {l s : EReal} {e : ℝ} {θ : ℝ × ℝ}

/-! ## What is left after an age -/

/-- `√q` and `z` at the parameters `(μ, q)`: the age `v` has `z = (μ + q v) / √q`. -/
lemma std_eq (h : 0 < θ.2) (v : ℝ) : √θ.2 * ((θ.1 + θ.2 * v) / √θ.2) = θ.1 + θ.2 * v ∧ (θ.1 + θ.2 * v) / √θ.2 = θ.1 / √θ.2 + √θ.2 * v := by
  have b0 := sqrt_pos.2 h
  refine ⟨by field_simp, ?_⟩
  rw [add_div]; congr 1
  rw [div_eq_iff b0.ne']; linear_combination -v * mul_self_sqrt h.le

/-- What is left of the area beyond `x`; all of it for no age. -/
noncomputable def leftOf (θ : ℝ × ℝ) : EReal → ℝ
  | (x : ℝ) => tailN ((θ.1 + θ.2 * x) / √θ.2)
  | _ => allArea

@[simp] lemma leftOf_coe (θ : ℝ × ℝ) (x : ℝ) : leftOf θ (x : EReal) = tailN ((θ.1 + θ.2 * x) / √θ.2) := rfl
@[simp] lemma leftOf_bot (θ : ℝ × ℝ) : leftOf θ ⊥ = allArea := rfl

lemma leftOf_pos (θ : ℝ × ℝ) (x : EReal) : 0 < leftOf θ x := by
  induction x with
  | bot => exact allArea_pos
  | top => exact allArea_pos
  | coe x => exact tailN_pos _

/-- The integral without an upper end, but for a number that is the same for all ages. -/
lemma whole_left (h : 0 < θ.2) (hs : s < ⊤) : ∃ K > 0, ∀ x : EReal, x < ⊤ → whole x ⊤ θ = K * leftOf θ x := by
  have b0 := sqrt_pos.2 h
  have hA := allArea_pos
  set b := √θ.2
  set m := θ.1 / b
  have e : ((b * m, b ^ 2) : ℝ × ℝ) = θ := Prod.ext (by simp only [m]; field_simp) (sq_sqrt h.le)
  refine ⟨exp (m ^ 2 / 2) / b, by positivity, fun x hx => ?_⟩
  have k := normal_chance hx b0 m
  rw [e] at k
  have c : chanceIn normF m b x ⊤ = leftOf θ x / allArea := by
    induction x with
    | bot => simp [chanceIn, hA.ne']
    | top => exact absurd hx (lt_irrefl _)
    | coe x =>
      simp only [chanceIn, failedBy_top, failedBy_coe, normF, leftOf_coe, tailN]
      have e3 : (θ.1 + θ.2 * x) / √θ.2 = m + b * x := (std_eq h x).2
      rw [e3, sub_div, div_self hA.ne']
  rw [c] at k
  have p : exp (-m ^ 2 / 2) * exp (m ^ 2 / 2) = 1 := by rw [← exp_add]; ring_nf; simp
  generalize exp (-m ^ 2 / 2) = E1 at k p
  generalize exp (m ^ 2 / 2) = E2 at p ⊢
  have k2 : leftOf θ x = b * E1 * whole x ⊤ θ := by field_simp at k; linarith
  rw [k2]; field_simp; linear_combination -(whole x ⊤ θ) * p

lemma hasDeriv_logLeft (h : 0 < θ.2) (v : ℝ) : HasDerivAt (fun v : ℝ => -log (leftOf θ v)) (√θ.2 * hazN ((θ.1 + θ.2 * v) / √θ.2)) v := by
  have b0 := sqrt_pos.2 h
  have i : HasDerivAt (fun v : ℝ => (θ.1 + θ.2 * v) / √θ.2) √θ.2 v := by
    have := ((((hasDerivAt_id v).const_mul θ.2).const_add θ.1).div_const √θ.2)
    refine this.congr_deriv ?_
    rw [mul_one]; exact div_sqrt
  have := (((hasDeriv_tailN _).comp v i).log (tailN_pos _).ne').neg
  refine this.congr_deriv ?_
  simp only [Function.comp_apply, hazN]; ring

/-- The hazard run through between two ages, as an integral. -/
lemma hazard_between (h : 0 < θ.2) (x y : ℝ) : ∫ v in x..y, √θ.2 * hazN ((θ.1 + θ.2 * v) / √θ.2) = log (leftOf θ x) - log (leftOf θ y) := by
  have ch : Continuous hazN := continuous_iff_continuousAt.2 fun z => (hasDeriv_hazN z).continuousAt
  have c : Continuous fun v : ℝ => √θ.2 * hazN ((θ.1 + θ.2 * v) / √θ.2) := continuous_const.mul (ch.comp (by fun_prop))
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun v _ => hasDeriv_logLeft h v) (c.intervalIntegrable _ _)]; ring

/-- What is left falls with the age. -/
lemma leftOf_anti (h : 0 < θ.2) {x : EReal} {y : ℝ} (hxy : x ≤ y) : leftOf θ y ≤ leftOf θ x := by
  induction x with
  | bot => have := area_pos ((θ.1 + θ.2 * y) / √θ.2); simp only [leftOf_coe, leftOf_bot, tailN]; linarith
  | top => exact absurd hxy (not_le.2 (EReal.coe_lt_top y))
  | coe x =>
    have hxy := EReal.coe_le_coe_iff.1 hxy
    have : (θ.1 + θ.2 * x) / √θ.2 ≤ (θ.1 + θ.2 * y) / √θ.2 := div_le_div_of_nonneg_right (by have := mul_le_mul_of_nonneg_left hxy h.le; linarith) (sqrt_nonneg _)
    have := area_strictMono.monotone this
    simp only [leftOf_coe, tailN]; linarith

/-! ## Lemma 12 -/

lemma measurable_hazN : Measurable hazN := (continuous_iff_continuousAt.2 fun z => (hasDeriv_hazN z).continuousAt).measurable
lemma measurable_hazSlope : Measurable hazSlope := measurable_hazN.mul (measurable_hazN.sub measurable_id)

/-- **Lemma 12** of truncated_regressions.rst. A unit that ran from `l` to `s` in a window without an upper end. For any (measurable) numbers `z0(v)`, on the stretch from `x` to `y`, a part of that from `l` to `s` or all of it:
the log of its chance is at most `-(I0 √q + I1 μ + I2 q)`, and `I0` is above 0. -/
theorem ran_on (h : 0 < θ.2) {x y s : ℝ} (hlx : l ≤ x) (hxy : x < y) (hys : y ≤ s) {z0 : ℝ → ℝ} (hz : Measurable z0) :
    logWhole s ⊤ θ - logWhole l ⊤ θ ≤
        -((∫ v in x..y, (hazN (z0 v) - z0 v * hazSlope (z0 v))) * √θ.2 + (∫ v in x..y, hazSlope (z0 v)) * θ.1 + (∫ v in x..y, v * hazSlope (z0 v)) * θ.2) ∧
      0 < ∫ v in x..y, (hazN (z0 v) - z0 v * hazSlope (z0 v)) := by
  have b0 := sqrt_pos.2 h
  -- the three integrals are there
  have fin : ∀ {f : ℝ → ℝ}, Measurable f → ∀ C, (∀ v, |f v| ≤ C) → IntervalIntegrable f volume x y := fun {f} hf C hC =>
    (intervalIntegrable_const (c := C)).mono_fun hf.aestronglyMeasurable (Eventually.of_forall fun v => by
      show ‖f v‖ ≤ ‖C‖
      rw [Real.norm_eq_abs, Real.norm_eq_abs]; exact (hC v).trans (le_abs_self C))
  have m0 : Measurable fun v => hazSlope (z0 v) := measurable_hazSlope.comp hz
  have i1 := fin m0 1 fun v => by
    have a := hazN_slope (z0 v)
    rw [hazSlope, abs_of_pos a.1]; exact a.2.le
  have i0 : IntervalIntegrable (fun v => hazN (z0 v) - z0 v * hazSlope (z0 v)) volume x y := fin ((measurable_hazN.comp hz).sub (hz.mul m0)) (hazN 0) fun v => by
    obtain ⟨-, -, -, p, u⟩ := normal_hazard (z0 v)
    show |hazN (z0 v) - z0 v * hazSlope (z0 v)| ≤ _
    rw [hazSlope, abs_of_pos p]; exact u
  have i2 : IntervalIntegrable (fun v => v * hazSlope (z0 v)) volume x y := i1.continuousOn_mul continuousOn_id
  have pos : 0 < ∫ v in x..y, (hazN (z0 v) - z0 v * hazSlope (z0 v)) :=
    intervalIntegral.intervalIntegral_pos_of_pos_on i0 (fun v _ => (normal_hazard (z0 v)).2.2.2.1) hxy
  refine ⟨?_, pos⟩
  -- the log of the chance is at most minus the hazard over the stretch
  have hl : l < ⊤ := hlx.trans_lt (EReal.coe_lt_top x)
  obtain ⟨K, K0, hK⟩ := whole_left (s := l) h hl
  have a1 : logWhole s ⊤ θ - logWhole l ⊤ θ = log (leftOf θ s) - log (leftOf θ l) := by
    rw [logWhole, logWhole, hK _ (EReal.coe_lt_top s), hK _ hl, log_mul K0.ne' (leftOf_pos _ _).ne', log_mul K0.ne' (leftOf_pos _ _).ne']; ring
  have a2 : log (leftOf θ s) ≤ log (leftOf θ y) := log_le_log (leftOf_pos _ _) (leftOf_anti h (EReal.coe_le_coe_iff.2 hys))
  have a3 : log (leftOf θ x) ≤ log (leftOf θ l) := log_le_log (leftOf_pos _ _) (leftOf_anti h hlx)
  have hz' := hazard_between h x y
  -- the hazard is above its tangents
  have ch : Continuous hazN := continuous_iff_continuousAt.2 fun z => (hasDeriv_hazN z).continuousAt
  have ci : IntervalIntegrable (fun v : ℝ => √θ.2 * hazN ((θ.1 + θ.2 * v) / √θ.2)) volume x y :=
    (continuous_const.mul (ch.comp (by fun_prop : Continuous fun v : ℝ => (θ.1 + θ.2 * v) / √θ.2))).intervalIntegrable _ _
  have low : ∫ v in x..y, (√θ.2 * (hazN (z0 v) - z0 v * hazSlope (z0 v)) + (θ.1 * hazSlope (z0 v) + θ.2 * (v * hazSlope (z0 v)))) ≤ ∫ v in x..y, √θ.2 * hazN ((θ.1 + θ.2 * v) / √θ.2) := by
    refine intervalIntegral.integral_mono_on hxy.le ((i0.const_mul _).add ((i1.const_mul _).add (i2.const_mul _))) ci fun v _ => ?_
    have t := mul_le_mul_of_nonneg_left (hazN_tangent ((θ.1 + θ.2 * v) / √θ.2) (z0 v)).1 b0.le
    have e := (std_eq h v).1
    refine le_trans (le_of_eq ?_) t
    simp only [hazSlope]; linear_combination -(hazN (z0 v) * (hazN (z0 v) - z0 v)) * e
  rw [intervalIntegral.integral_add (i0.const_mul _) ((i1.const_mul _).add (i2.const_mul _)), intervalIntegral.integral_add (i1.const_mul _) (i2.const_mul _),
    intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul, hz'] at low
  rw [a1]; linarith

section ceilings
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {c : Cell E} {M : Set E}

/-- A cell whose points and directions have `q ≥ 0` has `q ≥ 0` all over. -/
lemma cell_nonneg {q : E →L[ℝ] ℝ} (hp : ∀ j, 0 ≤ q (c.P j)) (hd : ∀ k, 0 ≤ q (c.D k)) : ∀ θ ∈ c.set, 0 ≤ q θ := by
  have : c.set ⊆ {θ | 0 ≤ q θ} := cell_induction ((convex_Ici (0 : ℝ)).linear_preimage q.toLinearMap) hp fun k θ hθ t ht => by
    show 0 ≤ q (θ + t • c.D k)
    rw [map_add, map_smul, smul_eq_mul]; exact add_nonneg hθ (mul_nonneg ht (hd k))
  exact this

/-- **Lemma 12** as a ceiling over a cell: the right side is convex, its values at the points, `q = 0` included, are finite, and its slope along a direction `(μ, q)` is `-(I1 μ + I2 q)`. -/
theorem ran_on_ceiling (m q : E →L[ℝ] ℝ) (hp : ∀ j, 0 ≤ q (c.P j)) (hd : ∀ k, 0 ≤ q (c.D k)) {I0 : ℝ} (h0 : 0 ≤ I0) (I1 I2 : ℝ) :
    IsCeiling c M (fun θ => -(I0 * √(q θ) + I1 * m θ + I2 * q θ)) (fun j => -(I0 * √(q (c.P j)) + I1 * m (c.P j) + I2 * q (c.P j))) fun k => -(I1 * m (c.D k) + I2 * q (c.D k)) := by
  have nn := cell_nonneg hp hd
  refine sublinear_ceiling ⟨c.convex, fun x hx y hy a b ha hb hab => ?_⟩ fun k θ hθ t ht => ?_
  · have := strictConcaveOn_sqrt.concaveOn.2 (mem_Ici.2 (nn x hx)) (mem_Ici.2 (nn y hy)) ha hb hab
    simp only [smul_eq_mul, map_add, map_smul] at this ⊢
    have := mul_le_mul_of_nonneg_left this h0
    linarith
  · simp only [map_add, map_smul, smul_eq_mul]
    have : √(q θ) ≤ √(q θ + t * q (c.D k)) := sqrt_le_sqrt (by have := mul_nonneg ht (hd k); linarith)
    have := mul_le_mul_of_nonneg_left this h0
    linarith

end ceilings

/-! ## Lemma 13: the perspective of the hazard -/

open Classical in
/-- `T h(w / T)`, and `max(w, 0)` for `T = 0`. -/
noncomputable def persp (w T : ℝ) : ℝ := if T = 0 then max w 0 else T * hazN (w / T)

lemma persp_zero (w : ℝ) : persp w 0 = max w 0 := by simp [persp]
lemma persp_pos {T : ℝ} (hT : 0 < T) (w : ℝ) : persp w T = T * hazN (w / T) := by simp [persp, hT.ne']

/-- Up by `y` the hazard rises by at most `max(y, 0)`. -/
lemma hazN_rise (x y : ℝ) : hazN (x + y) ≤ hazN x + max y 0 := by
  rcases le_total 0 y with h | h
  · have m : Antitone fun z => hazN z - z := antitone_of_hasDerivAt_nonpos (fun z => (hasDeriv_hazN z).sub (hasDerivAt_id z)) fun z => by
      show hazN z * (hazN z - z) - 1 ≤ 0
      linarith [(hazN_slope z).2]
    have := m (show x ≤ x + y by linarith)
    simp only at this; rw [max_eq_left h]; linarith
  · have := hazN_mono.monotone (show x + y ≤ x by linarith)
    rw [max_eq_right h]; linarith

/-- It is subadditive. -/
lemma persp_add {T T' : ℝ} (hT : 0 < T) (hT' : 0 ≤ T') (w w' : ℝ) : persp (w + w') (T + T') ≤ persp w T + persp w' T' := by
  rcases hT'.eq_or_lt with rfl | hT'
  · rw [add_zero, persp_zero, persp_pos hT, persp_pos hT]
    have a := mul_le_mul_of_nonneg_left (hazN_rise (w / T) (w' / T)) hT.le
    have e : w / T + w' / T = (w + w') / T := by ring
    have e2 : T * max (w' / T) 0 = max w' 0 := by rw [mul_max_of_nonneg _ _ hT.le, mul_zero]; congr 1; field_simp
    rw [e, mul_add, e2] at a; exact a
  · have S : 0 < T + T' := add_pos hT hT'
    rw [persp_pos hT, persp_pos hT', persp_pos S]
    have c := (normal_hazard 0).2.2.1.convexOn.2 (mem_univ (w / T)) (mem_univ (w' / T')) (div_pos hT S).le (div_pos hT' S).le (by field_simp)
    simp only [smul_eq_mul] at c
    have e : T / (T + T') * (w / T) + T' / (T + T') * (w' / T') = (w + w') / (T + T') := by field_simp
    rw [e] at c
    have := mul_le_mul_of_nonneg_left c S.le
    refine this.trans (le_of_eq ?_)
    field_simp

/-- And homogeneous. -/
lemma persp_scale {t : ℝ} (ht : 0 < t) (w T : ℝ) : persp (t * w) (t * T) = t * persp w T := by
  by_cases h : T = 0
  · rw [h, mul_zero, persp_zero, persp_zero, mul_max_of_nonneg _ _ ht.le, mul_zero]
  · have : t * T ≠ 0 := mul_ne_zero ht.ne' h
    simp only [persp, h, this, ite_false]
    rw [mul_div_mul_left _ _ ht.ne']; ring

/-- It rises with `T`. -/
lemma persp_mono {T T' : ℝ} (hT : 0 < T) (h : T ≤ T') (w : ℝ) : persp w T ≤ persp w T' := by
  have hT' := hT.trans_le h
  rw [persp_pos hT, persp_pos hT']
  set z := w / T with hz
  have ew : w = z * T := by rw [hz]; field_simp
  have a := mul_le_mul_of_nonneg_left (hazN_tangent (w / T') z).1 hT'.le
  have p := (normal_hazard z).2.2.2.1
  have e : T' * (hazN z + hazN z * (hazN z - z) * (w / T' - z)) = T' * (hazN z - z * (hazN z * (hazN z - z))) + hazN z * (hazN z - z) * w := by field_simp; ring
  rw [e] at a
  have k := mul_le_mul_of_nonneg_right h p.le
  have e2 : T * hazN z = T * (hazN z - z * (hazN z * (hazN z - z))) + hazN z * (hazN z - z) * w := by rw [ew]; ring
  rw [e2]; linarith

lemma persp_ge {T : ℝ} (hT : 0 ≤ T) (w : ℝ) : max w 0 ≤ persp w T := by
  rcases hT.eq_or_lt with rfl | hT
  · rw [persp_zero]
  · rw [persp_pos hT]
    refine max_le ?_ (mul_pos hT (hazN_pos _)).le
    have := mul_le_mul_of_nonneg_left (lt_hazN (w / T)).le hT.le
    rwa [mul_div_cancel₀ _ hT.ne'] at this

lemma persp_nonneg {T : ℝ} (hT : 0 ≤ T) (w : ℝ) : 0 ≤ persp w T := (le_max_right _ _).trans (persp_ge hT w)

lemma persp_continuous {T : ℝ} (hT : 0 ≤ T) : Continuous fun w => persp w T := by
  rcases hT.eq_or_lt with rfl | hT
  · simp only [persp_zero]; fun_prop
  · simp only [persp_pos hT]
    have ch : Continuous hazN := continuous_iff_continuousAt.2 fun z => (hasDeriv_hazN z).continuousAt
    exact continuous_const.mul (ch.comp (continuous_id.div_const T))

/-! ## Lemma 13 -/

/-- `T = (r0 + q / r0) / 2`, at least `√q`. -/
noncomputable def meanRoot (r0 q : ℝ) : ℝ := (r0 + q / r0) / 2

lemma meanRoot_ge {r0 q : ℝ} (h0 : 0 < r0) (hq : 0 ≤ q) : 0 < meanRoot r0 q ∧ √q ≤ meanRoot r0 q := by
  refine ⟨by unfold meanRoot; positivity, ?_⟩
  have e : meanRoot r0 q - √q = (r0 - √q) ^ 2 / (2 * r0) := by
    unfold meanRoot; field_simp; linear_combination -(sq_sqrt hq)
  have : 0 ≤ (r0 - √q) ^ 2 / (2 * r0) := by positivity
  linarith

/-- `K` of the page. -/
noncomputable def capK (s : EReal) (e r0 : ℝ) (θ : ℝ × ℝ) : ℝ := ∫ v in ages s e, persp (θ.1 + θ.2 * v) (meanRoot r0 θ.2)

/-- Its slope along a direction: the same with `T = q / (2 r0)`. -/
noncomputable def capSlope (s : EReal) (e r0 : ℝ) (d : ℝ × ℝ) : ℝ := ∫ v in ages s e, persp (d.1 + d.2 * v) (d.2 / (2 * r0))

/-- The integrals are there: with a finite start for `q ≥ 0`, and from `-∞` for `q > 0`, or for a level direction with `μ ≤ 0`. -/
lemma persp_integrable {s : EReal} (hse : s < e) {μ q T : ℝ} (hT : 0 ≤ T) (hs : s = ⊥ → (0 < q ∧ 0 < T) ∨ (T = 0 ∧ q = 0 ∧ μ ≤ 0)) :
    IntegrableOn (fun v => persp (μ + q * v) T) (ages s e) := by
  have cp : Continuous fun v : ℝ => persp (μ + q * v) T := (persp_continuous hT).comp (by fun_prop)
  induction s with
  | top => exact absurd hse (not_lt.2 le_top)
  | coe s =>
    refine (cp.continuousOn.integrableOn_compact (isCompact_Icc (a := s) (b := e))).mono_set fun v hv => ?_
    exact ⟨(EReal.coe_lt_coe_iff.1 hv.1).le, (EReal.coe_lt_coe_iff.1 hv.2).le⟩
  | bot =>
    rcases hs rfl with ⟨hq, hT⟩ | ⟨rfl, rfl, hμ⟩
    · -- `h(z) ≤ φ(z) / (what is left at the end)`
      set ze := (μ + q * e) / T
      have g : Integrable fun v => T / tailN ze * bell (μ / T + q / T * v) := ((integrable_bell.comp_add_left (μ / T)).comp_mul_left' (div_pos hq hT).ne').const_mul _
      refine Integrable.mono' g.integrableOn cp.aestronglyMeasurable ((ae_restrict_mem (measurable_ages _ _)).mono fun v hv => ?_)
      have hv : v < e := EReal.coe_lt_coe_iff.1 hv.2
      rw [Real.norm_of_nonneg (persp_nonneg hT.le _), persp_pos hT, hazN]
      have e1 : (μ + q * v) / T = μ / T + q / T * v := by ring
      have le : tailN ze ≤ tailN ((μ + q * v) / T) := by
        have : (μ + q * v) / T ≤ ze := div_le_div_of_nonneg_right (by have := mul_le_mul_of_nonneg_left hv.le hq.le; linarith) hT.le
        have := area_strictMono.monotone this
        unfold tailN; linarith
      have := div_le_div_of_nonneg_left (bell_pos ((μ + q * v) / T)).le (tailN_pos ze) le
      calc _ ≤ T * (bell ((μ + q * v) / T) / tailN ze) := mul_le_mul_of_nonneg_left this hT.le
        _ = _ := by rw [e1]; ring
    · have : (fun v : ℝ => persp (μ + 0 * v) 0) = fun _ => 0 := by funext v; rw [zero_mul, add_zero, persp_zero, max_eq_right hμ]
      rw [this]; exact integrable_zero _ _ _

/-- The hazard from `s` to `e`, which is not known to be alive at any age if `s = -∞`. -/
noncomputable def hazardTo (θ : ℝ × ℝ) (s : EReal) (e : ℝ) : ℝ := ∫ v in ages s e, √θ.2 * hazN ((θ.1 + θ.2 * v) / √θ.2)

lemma hazardTo_eq (h : 0 < θ.2) (hse : s < e) : hazardTo θ s e = log (leftOf θ s) - log (leftOf θ e) := by
  induction s with
  | top => exact absurd hse (not_lt.2 le_top)
  | coe s =>
    have hse := EReal.coe_lt_coe_iff.1 hse
    have : ages s e = Ioo s e := by ext v; simp [ages]
    rw [hazardTo, this, ← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le hse.le, hazard_between h]
  | bot =>
    have b0 := sqrt_pos.2 h
    have a : ages ⊥ e = Iio e := by ext v; simp [ages]
    have int : IntegrableOn (fun v : ℝ => √θ.2 * hazN ((θ.1 + θ.2 * v) / √θ.2)) (Iic e) := by
      have := persp_integrable (s := ⊥) (e := e) (EReal.bot_lt_coe e) (μ := θ.1) (q := θ.2) b0.le fun _ => Or.inl ⟨h, b0⟩
      rw [a] at this
      simp only [persp_pos b0] at this
      rw [integrableOn_Iic_iff_integrableOn_Iio]; exact this
    have lim : Tendsto (fun v : ℝ => -log (leftOf θ v)) atBot (𝓝 (-log allArea)) := by
      have dn : Tendsto (fun v : ℝ => (θ.1 + θ.2 * v) / √θ.2) atBot atBot := (tendsto_atBot_add_const_left _ _ (tendsto_id.const_mul_atBot h)).atBot_div_const b0
      have t : Tendsto (fun v : ℝ => tailN ((θ.1 + θ.2 * v) / √θ.2)) atBot (𝓝 (allArea - 0)) := (area_atBot.comp dn).const_sub _
      rw [sub_zero] at t
      exact (t.log allArea_pos.ne').neg
    rw [hazardTo, a, ← integral_Iic_eq_integral_Iio, integral_Iic_of_hasDerivAt_of_tendsto' (fun v _ => hasDeriv_logLeft h v) int lim]
    simp only [leftOf_bot]; ring

/-- A range in a window without an upper end adds what Lemma 12 is about and `log(1 - e^(-H))`, `H` the hazard from `s` to `e`. -/
theorem range_splits (h : 0 < θ.2) (hse : s < e) :
    logWhole s e θ - logWhole l ⊤ θ = (logWhole s ⊤ θ - logWhole l ⊤ θ) + log (1 - exp (-hazardTo θ s e)) ∧ 0 < hazardTo θ s e := by
  have hs : s < ⊤ := hse.trans (EReal.coe_lt_top e)
  obtain ⟨K, K0, hK⟩ := whole_left (s := s) h hs
  have p1 := leftOf_pos θ s
  have p2 := leftOf_pos θ e
  -- the parts add up
  have t := there_of_pos (A := s) (B := ⊤) h
  have add : whole s ⊤ θ = whole s e θ + whole e ⊤ θ := by
    have d : Disjoint (ages s e) (ages e ⊤) := Set.disjoint_left.2 fun v h1 h2 => lt_asymm h1.2 h2.1
    have u : ages s ⊤ =ᵐ[volume] ages s e ∪ ages e ⊤ := by
      have z : volume ({e} : Set ℝ) = 0 := Real.volume_singleton
      have : ∀ᵐ v : ℝ, v ≠ e := by rw [ae_iff]; simp [z]
      filter_upwards [this] with v hv
      refine ⟨fun h1 => ?_, ?_⟩
      · have h1 : (s : EReal) < v ∧ (v : EReal) < ⊤ := h1
        rcases lt_or_gt_of_ne hv with h2 | h2
        · exact Or.inl ⟨h1.1, EReal.coe_lt_coe_iff.2 h2⟩
        · exact Or.inr ⟨EReal.coe_lt_coe_iff.2 h2, h1.2⟩
      · rintro (h1 | h1)
        · exact ⟨h1.1, EReal.coe_lt_top v⟩
        · exact ⟨hse.trans h1.1, h1.2⟩
    rw [whole, setIntegral_congr_set u, setIntegral_union d (measurable_ages _ _) (there_of_pos h) (there_of_pos h)]; rfl
  have w0 := whole_there hse (there_of_pos (A := s) (B := e) h)
  have w1 := whole_there hs t
  have e1 := hK s hs
  have e2 := hK e (EReal.coe_lt_top e)
  have H := hazardTo_eq h hse
  have ex : exp (-hazardTo θ s e) = leftOf θ e / leftOf θ s := by rw [H, neg_sub, exp_sub, exp_log p1, exp_log p2]
  have lt : leftOf θ e < leftOf θ s := by
    rw [e1, e2] at add
    have : 0 < K * (leftOf θ s - leftOf θ e) := by rw [mul_sub]; linarith
    linarith [pos_of_mul_pos_right this K0.le]
  have ratio : 1 - exp (-hazardTo θ s e) = whole s e θ / whole s ⊤ θ := by
    rw [ex, e1]
    have : whole s e θ = K * leftOf θ s - K * leftOf θ e := by rw [← e1, ← e2]; linarith
    rw [this]; field_simp
  refine ⟨?_, by rw [H, sub_pos]; exact log_lt_log p2 lt⟩
  rw [ratio, log_div w0.ne' w1.ne']; simp only [logWhole]; ring

/-- **Lemma 13** of truncated_regressions.rst. For any `H0 > 0` and `r0 > 0`, with `c = 1 / (e^H0 - 1)`: `log(1 - e^(-H)) ≤ log(1 - e^(-H0)) - c H0 + c K`. -/
theorem failed_between (h : 0 < θ.2) (hse : s < e) {H0 r0 : ℝ} (hH : 0 < H0) (h0 : 0 < r0) :
    log (1 - exp (-hazardTo θ s e)) ≤ log (1 - exp (-H0)) - 1 / (exp H0 - 1) * H0 + 1 / (exp H0 - 1) * capK s e r0 θ := by
  have b0 := sqrt_pos.2 h
  obtain ⟨T0, Tq⟩ := meanRoot_ge h0 h.le
  have hp : 0 < hazardTo θ s e := (range_splits (l := s) h hse).2
  -- the hazard is at most `K`
  have le : hazardTo θ s e ≤ capK s e r0 θ := by
    have i1 := persp_integrable (e := e) hse (μ := θ.1) (q := θ.2) b0.le fun _ => Or.inl ⟨h, b0⟩
    have i2 := persp_integrable (e := e) hse (μ := θ.1) (q := θ.2) T0.le fun _ => Or.inl ⟨h, T0⟩
    have e1 : hazardTo θ s e = ∫ v in ages s e, persp (θ.1 + θ.2 * v) √θ.2 := by simp only [hazardTo, persp_pos b0]
    rw [e1]
    exact setIntegral_mono_on i1 i2 (measurable_ages _ _) fun v _ => persp_mono b0 Tq _
  -- the tangent of a concave function
  have g1 : ∀ x : ℝ, 0 < x → 0 < 1 - exp (-x) := fun x hx => sub_pos.2 (exp_lt_one_iff.2 (neg_lt_zero.2 hx))
  have cc : ConcaveOn ℝ (Ioi 0) fun x : ℝ => log (1 - exp (-x)) := by
    refine ⟨convex_Ioi 0, fun x hx y hy a b ha hb hab => ?_⟩
    have k : a * (1 - exp (-x)) + b * (1 - exp (-y)) ≤ 1 - exp (-(a * x + b * y)) := by
      have := convexOn_exp.2 (mem_univ (-x)) (mem_univ (-y)) ha hb hab
      simp only [smul_eq_mul] at this
      rw [show -(a * x + b * y) = a * -x + b * -y by ring]
      linarith [show a * (1 - exp (-x)) + b * (1 - exp (-y)) = (a + b) - (a * exp (-x) + b * exp (-y)) by ring]
    have l := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (g1 x hx)) (mem_Ioi.2 (g1 y hy)) ha hb hab
    simp only [smul_eq_mul] at l ⊢
    have pm : 0 < a * (1 - exp (-x)) + b * (1 - exp (-y)) := by
      have := (convex_Ioi (0 : ℝ)) (mem_Ioi.2 (g1 x hx)) (mem_Ioi.2 (g1 y hy)) ha hb hab
      simpa using this
    exact l.trans (log_le_log pm k)
  have d : HasDerivAt (fun x : ℝ => log (1 - exp (-x))) (1 / (exp H0 - 1)) H0 := by
    have := (((hasDerivAt_neg H0).exp).const_sub 1).log (g1 H0 hH).ne'
    refine this.congr_deriv ?_
    have p : exp (-H0) * exp H0 = 1 := by rw [← exp_add]; simp
    have n1 := (g1 H0 hH).ne'
    have n2 : exp H0 - 1 ≠ 0 := (sub_pos.2 (one_lt_exp_iff.2 hH)).ne'
    rw [div_eq_div_iff n1 n2]; linear_combination p
  have t := concave_le_tangent cc (mem_Ioi.2 hH) (mem_Ioi.2 hp) d.hasFDerivAt
  simp only [ContinuousLinearMap.toSpanSingleton_apply, smul_eq_mul] at t
  have c0 : 0 ≤ 1 / (exp H0 - 1) := (div_pos one_pos (sub_pos.2 (one_lt_exp_iff.2 hH))).le
  have := mul_le_mul_of_nonneg_left le c0
  linarith

/-- **Lemma 13**, `K` as the page has it second: `T²/q` times the integral of `h` between the two ends in spreads `T`. -/
theorem capK_eq {s : ℝ} (hse : s < e) (h : 0 < θ.2) {r0 : ℝ} (h0 : 0 < r0) :
    capK s e r0 θ = meanRoot r0 θ.2 ^ 2 / θ.2 * ∫ z in (θ.1 + θ.2 * s) / meanRoot r0 θ.2..(θ.1 + θ.2 * e) / meanRoot r0 θ.2, hazN z := by
  obtain ⟨T0, -⟩ := meanRoot_ge h0 h.le
  have a : ages s e = Ioo s e := by ext v; simp [ages]
  unfold capK
  set T := meanRoot r0 θ.2
  rw [a, ← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le hse.le]
  simp only [persp_pos T0]
  have k := intervalIntegral.mul_integral_comp_add_mul (f := hazN) (a := s) (b := e) (θ.2 / T) (θ.1 / T)
  have e1 : ∀ v, θ.1 / T + θ.2 / T * v = (θ.1 + θ.2 * v) / T := fun v => by ring
  simp only [e1] at k
  rw [intervalIntegral.integral_const_mul, ← k]; field_simp

/-- Its bound along a direction. -/
lemma capK_line {s : EReal} (hse : s < e) {r0 : ℝ} (h0 : 0 < r0) {θ d : ℝ × ℝ} (hθ : 0 ≤ θ.2) (hs : s = ⊥ → 0 < θ.2) (hd : 0 ≤ d.2) (hds : s = ⊥ → 0 < d.2 ∨ d.1 ≤ 0) {t : ℝ} (ht : 0 ≤ t) :
    capK s e r0 (θ + t • d) ≤ capK s e r0 θ + t * capSlope s e r0 d := by
  rcases ht.eq_or_lt with rfl | ht
  · simp
  have T0 := (meanRoot_ge h0 hθ).1
  have D0 : 0 ≤ d.2 / (2 * r0) := by positivity
  have i1 := persp_integrable (e := e) hse (μ := θ.1) (q := θ.2) T0.le fun h => Or.inl ⟨hs h, T0⟩
  have i2 := persp_integrable (e := e) hse (μ := d.1) (q := d.2) D0 fun h => by
    rcases hd.eq_or_lt with h' | h'
    · exact Or.inr ⟨by rw [← h', zero_div], h'.symm, (hds h).resolve_left (by rw [← h']; exact lt_irrefl _)⟩
    · exact Or.inl ⟨h', by positivity⟩
  have hq : 0 ≤ (θ + t • d).2 := add_nonneg hθ (mul_nonneg ht.le hd)
  have i3 := persp_integrable (e := e) hse (μ := (θ + t • d).1) (q := (θ + t • d).2) (meanRoot_ge h0 hq).1.le fun h =>
    Or.inl ⟨lt_of_lt_of_le (hs h) (le_add_of_nonneg_right (mul_nonneg ht.le hd)), (meanRoot_ge h0 hq).1⟩
  have eT : meanRoot r0 (θ + t • d).2 = meanRoot r0 θ.2 + t * (d.2 / (2 * r0)) := by
    simp only [meanRoot, Prod.snd_add, Prod.smul_snd, smul_eq_mul]; field_simp; ring
  have := setIntegral_mono_on i3 (i1.add (i2.const_mul t)) (measurable_ages _ _) fun v _ => by
    have ew : (θ + t • d).1 + (θ + t • d).2 * v = (θ.1 + θ.2 * v) + t * (d.1 + d.2 * v) := by simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
    rw [ew, eT, Pi.add_apply, ← persp_scale ht]
    exact persp_add T0 (mul_nonneg ht.le D0) _ _
  refine this.trans (le_of_eq ?_)
  simp only [Pi.add_apply]
  rw [integral_add i1 (i2.const_mul t), integral_const_mul]; rfl

section ceilings
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {c : Cell E} {M : Set E}

/-- **Lemma 13** as a ceiling over a cell: `K` is convex, and its values at the points and the slopes `capSlope` along the directions are a ceiling. With `s = -∞` the points have `q > 0`, and each direction has `q > 0` or `μ ≤ 0`. -/
theorem capK_ceiling (hse : s < e) {r0 : ℝ} (h0 : 0 < r0) (m q : E →L[ℝ] ℝ) (hp : ∀ j, 0 ≤ q (c.P j)) (hps : s = ⊥ → ∀ j, 0 < q (c.P j)) (hd : ∀ k, 0 ≤ q (c.D k))
    (hds : s = ⊥ → ∀ k, 0 < q (c.D k) ∨ m (c.D k) ≤ 0) :
    IsCeiling c M (fun θ => capK s e r0 (m θ, q θ)) (fun j => capK s e r0 (m (c.P j), q (c.P j))) fun k => capSlope s e r0 (m (c.D k), q (c.D k)) := by
  have nn := cell_nonneg hp hd
  have pp : s = ⊥ → ∀ θ ∈ c.set, 0 < q θ := fun h => by
    have : c.set ⊆ {θ | 0 < q θ} := cell_induction ((convex_Ioi (0 : ℝ)).linear_preimage q.toLinearMap) (hps h) fun k θ hθ t ht => by
      show 0 < q (θ + t • c.D k)
      rw [map_add, map_smul, smul_eq_mul]; exact add_pos_of_pos_of_nonneg hθ (mul_nonneg ht (hd k))
    exact this
  have int : ∀ θ ∈ c.set, IntegrableOn (fun v => persp (m θ + q θ * v) (meanRoot r0 (q θ))) (ages s e) := fun θ hθ =>
    persp_integrable hse (meanRoot_ge h0 (nn θ hθ)).1.le fun h => Or.inl ⟨pp h θ hθ, (meanRoot_ge h0 (nn θ hθ)).1⟩
  refine sublinear_ceiling ⟨c.convex, fun x hx y hy a b ha hb hab => ?_⟩ fun k θ hθ t ht => ?_
  · -- convex, age by age
    rcases ha.eq_or_lt with rfl | ha
    · obtain rfl : b = 1 := by linarith
      simp
    rcases hb.eq_or_lt with rfl | hb
    · obtain rfl : a = 1 := by linarith
      simp
    have := setIntegral_mono_on (int _ (c.convex hx hy ha.le hb.le hab)) (((int x hx).const_mul a).add ((int y hy).const_mul b)) (measurable_ages _ _) fun v _ => by
      have ew : m (a • x + b • y) + q (a • x + b • y) * v = a * (m x + q x * v) + b * (m y + q y * v) := by simp only [map_add, map_smul, smul_eq_mul]; ring
      have eT : meanRoot r0 (q (a • x + b • y)) = a * meanRoot r0 (q x) + b * meanRoot r0 (q y) := by
        simp only [map_add, map_smul, smul_eq_mul, meanRoot]; field_simp; linear_combination (-r0 ^ 2) * hab
      rw [ew, eT, Pi.add_apply, ← persp_scale ha, ← persp_scale hb]
      exact persp_add (mul_pos ha (meanRoot_ge h0 (nn x hx)).1) (mul_pos hb (meanRoot_ge h0 (nn y hy)).1).le _ _
    refine this.trans (le_of_eq ?_)
    simp only [Pi.add_apply]
    rw [integral_add ((int x hx).const_mul a) ((int y hy).const_mul b), integral_const_mul, integral_const_mul]; rfl
  · have := capK_line (e := e) hse h0 (θ := (m θ, q θ)) (d := (m (c.D k), q (c.D k))) (nn θ hθ) (fun h => pp h θ hθ) (hd k) (fun h => hds h k) ht
    have e1 : ((m (θ + t • c.D k), q (θ + t • c.D k)) : ℝ × ℝ) = (m θ, q θ) + t • (m (c.D k), q (c.D k)) := by simp
    show capK s e r0 (m (θ + t • c.D k), q (θ + t • c.D k)) ≤ _
    rw [e1]; exact this

end ceilings

/-- **Lemma 13**, the slope along a level direction: `max(μ, 0) (e - s)`, and 0 for `μ ≤ 0`, also where `s = -∞`. -/
theorem capSlope_level {r0 μ : ℝ} : (∀ s : ℝ, s < e → capSlope s e r0 (μ, 0) = max μ 0 * (e - s)) ∧ (μ ≤ 0 → ∀ s, capSlope s e r0 (μ, 0) = 0) := by
  have k : ∀ s, capSlope s e r0 (μ, 0) = ∫ _v in ages s e, max μ 0 := fun s => by
    simp only [capSlope, zero_mul, add_zero, zero_div, persp_zero]
  constructor
  · intro s hs
    have a : ages s e = Ioo s e := by ext v; simp [ages]
    rw [k, a, setIntegral_const, Measure.real, Real.volume_Ioo, ENNReal.toReal_ofReal (sub_pos.2 hs).le, smul_eq_mul, mul_comm]
  · intro h s
    rw [k, max_eq_right h]; simp

/-- **Lemma 13**, that this is the steepest slope of `K`, for a finite `s`. -/
theorem capK_steepest {s : ℝ} (hse : s < e) {r0 : ℝ} (h0 : 0 < r0) {θ d : ℝ × ℝ} (hθ : 0 ≤ θ.2) (hd : 0 ≤ d.2) :
    Tendsto (fun t : ℝ => capK s e r0 (θ + t • d) / t) atTop (𝓝 (capSlope s e r0 d)) := by
  have hse' : (s : EReal) < e := EReal.coe_lt_coe_iff.2 hse
  have nb : (s : EReal) ≠ ⊥ := EReal.coe_ne_bot s
  have D0 : 0 ≤ d.2 / (2 * r0) := by positivity
  have a : ages s e = Ioo s e := by ext v; simp [ages]
  -- `θ`'s part is bounded on the stretch
  let M := |θ.1| + θ.2 * (|s| + |e|)
  have hM : ∀ v ∈ ages s e, -(θ.1 + θ.2 * v) ≤ M := fun v hv => by
    rw [a] at hv
    have h1 : |v| ≤ |s| + |e| := by
      rcases abs_cases v with h | h
      · have := le_abs_self e; have := abs_nonneg s; linarith [hv.2]
      · have := neg_abs_le s; have := abs_nonneg e; linarith [hv.1]
    have h2 : -(θ.2 * v) ≤ θ.2 * (|s| + |e|) := by have := mul_le_mul_of_nonneg_left ((neg_le_abs v).trans h1) hθ; linarith
    have := neg_le_abs θ.1
    simp only [M]; linarith
  have M0 : 0 ≤ M := by have : 0 ≤ |s| + |e| := by positivity
                        exact add_nonneg (abs_nonneg _) (mul_nonneg hθ this)
  have i2 := persp_integrable (e := e) hse' (μ := d.1) (q := d.2) D0 fun h => absurd h nb
  have low : ∀ t : ℝ, 0 < t → t * capSlope s e r0 d - M * (e - s) ≤ capK s e r0 (θ + t • d) := fun t ht => by
    have hq : 0 ≤ (θ + t • d).2 := add_nonneg hθ (mul_nonneg ht.le hd)
    have T0 := (meanRoot_ge h0 hθ).1
    have eT : meanRoot r0 (θ + t • d).2 = meanRoot r0 θ.2 + t * (d.2 / (2 * r0)) := by
      simp only [meanRoot, Prod.snd_add, Prod.smul_snd, smul_eq_mul]; field_simp; ring
    have i3 := persp_integrable (e := e) hse' (μ := (θ + t • d).1) (q := (θ + t • d).2) (meanRoot_ge h0 hq).1.le fun h => absurd h nb
    have ic : IntegrableOn (fun _ : ℝ => M) (ages s e) := by rw [a]; exact integrableOn_const (by rw [Real.volume_Ioo]; exact ENNReal.ofReal_ne_top)
    have := setIntegral_mono_on ((i2.const_mul t).sub ic) i3 (measurable_ages _ _) fun v hv => by
      have ew : (θ + t • d).1 + (θ + t • d).2 * v = (θ.1 + θ.2 * v) + t * (d.1 + d.2 * v) := by simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
      rw [Pi.sub_apply, ← persp_scale ht, ew, eT, sub_le_iff_le_add]
      set w := t * (d.1 + d.2 * v)
      set T := t * (d.2 / (2 * r0))
      have T1 : 0 ≤ T := mul_nonneg ht.le D0
      have hm := hM v hv
      have up : persp w T ≤ persp w (meanRoot r0 θ.2 + T) := by
        rcases T1.eq_or_lt with h | h
        · rw [← h, persp_zero]; exact persp_ge (by linarith) w
        · exact persp_mono h (by linarith) w
      have k := persp_add (add_pos_of_pos_of_nonneg T0 T1) le_rfl ((θ.1 + θ.2 * v) + w) (-(θ.1 + θ.2 * v))
      rw [add_zero, persp_zero] at k
      have e2 : (θ.1 + θ.2 * v) + w + -(θ.1 + θ.2 * v) = w := by ring
      rw [e2] at k
      have : max (-(θ.1 + θ.2 * v)) 0 ≤ M := max_le hm M0
      linarith
    refine le_trans (le_of_eq ?_) this
    simp only [Pi.sub_apply]
    rw [integral_sub (i2.const_mul t) ic, integral_const_mul]
    have : ∫ _v in ages s e, M = M * (e - s) := by
      rw [a, setIntegral_const, Measure.real, Real.volume_Ioo, ENNReal.toReal_ofReal (sub_pos.2 hse).le, smul_eq_mul, mul_comm]
    rw [this]; rfl
  have line : ∀ k S : ℝ, Tendsto (fun t : ℝ => (t * S + k) / t) atTop (𝓝 S) := fun k S => by
    have a : Tendsto (fun t : ℝ => k / t + S) atTop (𝓝 (0 + S)) := (tendsto_const_nhds.div_atTop tendsto_id).add_const S
    rw [zero_add] at a
    refine a.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with t ht; field_simp; ring
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (line (-(M * (e - s))) (capSlope s e r0 d)) (line (capK s e r0 θ) (capSlope s e r0 d)) ?_ ?_
  · filter_upwards [eventually_gt_atTop 0] with t ht
    exact div_le_div_of_nonneg_right (by linarith [low t ht]) ht.le
  · filter_upwards [eventually_gt_atTop 0] with t ht
    exact div_le_div_of_nonneg_right (by linarith [capK_line (e := e) hse' h0 hθ (fun h => absurd h nb) hd (fun h => absurd h nb) ht.le]) ht.le

end Surpyval.TruncatedRegressions

#print axioms Surpyval.TruncatedRegressions.ran_on
#print axioms Surpyval.TruncatedRegressions.ran_on_ceiling
#print axioms Surpyval.TruncatedRegressions.range_splits
#print axioms Surpyval.TruncatedRegressions.failed_between
#print axioms Surpyval.TruncatedRegressions.capK_eq
#print axioms Surpyval.TruncatedRegressions.capK_ceiling
#print axioms Surpyval.TruncatedRegressions.capSlope_level
#print axioms Surpyval.TruncatedRegressions.capK_steepest
