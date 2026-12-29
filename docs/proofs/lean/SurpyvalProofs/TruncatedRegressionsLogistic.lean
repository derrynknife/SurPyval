import SurpyvalProofs.TruncatedRegressionsRows

/-!
# The logistic law: what a row is made of, and the ceilings of its parts

Lemma 4 of `docs/proofs/truncated_regressions.rst`, and what follows it there: a row is a linear function of `(μ, b)` with a few terms of four kinds, each concave or convex with a
known steepest slope, so each has the ceiling of Lemma 1 or of Lemma 2.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

/-- `ζ(z) = log(1 + e^z)`. -/
noncomputable def zeta (z : ℝ) : ℝ := log (1 + exp z)

/-- The logistic law, and its density. -/
noncomputable def logisF (z : ℝ) : ℝ := (1 + exp (-z))⁻¹
noncomputable def logisDens (z : ℝ) : ℝ := (1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹)

lemma logisF_eq (z : ℝ) : logisF z = exp z / (1 + exp z) := by
  have : exp (-z) * exp z = 1 := by rw [← exp_add]; simp
  have a := exp_pos z; have b := exp_pos (-z)
  rw [logisF]; field_simp; linear_combination -this

/-! ## Lemma 4 -/

section four
variable {μ b : ℝ}

/-- **Lemma 4**: a range with two finite ends. -/
lemma log_between {A B : ℝ} (hb : 0 < b) (hAB : A < B) :
    log (chanceIn logisF μ b A B) = μ + log b + J A B b - zeta (μ + b * A) - zeta (μ + b * B) := by
  have p := whole_pos hAB b
  have e := whole_eq hAB hb.ne'
  have e1 : chanceIn logisF μ b A B = exp μ * b * tiltInt (stretch A B) id 0 b / ((1 + exp (μ + b * A)) * (1 + exp (μ + b * B))) := by
    simp only [chanceIn, failedBy_coe]
    rw [logisF_eq, logisF_eq, e, exp_add, exp_add]
    have := exp_pos μ; have := exp_pos (b * A); have := exp_pos (b * B)
    field_simp; ring
  rw [e1, log_div (by positivity) (by positivity), log_mul (by positivity) p.ne', log_mul (exp_pos _).ne' hb.ne', log_exp, log_mul (by positivity) (by positivity)]
  simp only [zeta, J]; ring

/-- From the start. -/
lemma log_from_start (B : ℝ) : log (chanceIn logisF μ b ⊥ B) = μ + b * B - zeta (μ + b * B) := by
  simp only [chanceIn, failedBy_coe, failedBy_bot, sub_zero]
  rw [logisF_eq, log_div (exp_pos _).ne' (by positivity), log_exp, zeta]

/-- Without an end. -/
lemma log_to_end (A : ℝ) : log (chanceIn logisF μ b A ⊤) = -zeta (μ + b * A) := by
  simp only [chanceIn, failedBy_coe, failedBy_top]
  have : 1 - logisF (μ + b * A) = (1 + exp (μ + b * A))⁻¹ := by
    rw [logisF_eq]; have := exp_pos (μ + b * A); field_simp; ring
  rw [this, log_inv, zeta]

/-- The density. -/
lemma log_density {s : ℝ} (hb : 0 < b) : log (b * logisDens (μ + b * s)) = log b + (μ + b * s) - 2 * zeta (μ + b * s) := by
  have : logisDens (μ + b * s) = exp (μ + b * s) / (1 + exp (μ + b * s)) ^ 2 := by
    have e : logisDens (μ + b * s) = logisF (μ + b * s) * (1 - logisF (μ + b * s)) := rfl
    rw [e, logisF_eq]; have := exp_pos (μ + b * s); field_simp; ring
  rw [this, log_mul hb.ne' (by positivity), log_div (exp_pos _).ne' (by positivity), log_exp, log_pow, zeta]; push_cast; ring

end four

/-- The ends that a chance has, and so its terms: `1` where both are finite. -/
noncomputable def bothEnds : EReal → EReal → ℕ
  | (_ : ℝ), (_ : ℝ) => 1
  | _, _ => 0

/-- The weight of `log b` in a row. -/
noncomputable def logsOf (row : LineRow) : ℤ := (match row.seen with
  | .at _ => 1
  | .within A B => (bothEnds A B : ℤ)) - bothEnds row.l row.r

/-- The terms of the log of a chance but `log b`: linear, `J`, and `-ζ` at each finite end. -/
noncomputable def termsIn (μ b : ℝ) : EReal → EReal → ℝ
  | (A : ℝ), (B : ℝ) => μ + J A B b - zeta (μ + b * A) - zeta (μ + b * B)
  | ⊥, (B : ℝ) => μ + b * B - zeta (μ + b * B)
  | (A : ℝ), ⊤ => -zeta (μ + b * A)
  | _, _ => 0

@[simp] lemma bothEnds_coe (u v : ℝ) : bothEnds (u : EReal) (v : EReal) = 1 := rfl
@[simp] lemma bothEnds_bot (X : EReal) : bothEnds ⊥ X = 0 := rfl
@[simp] lemma bothEnds_top (X : EReal) : bothEnds X ⊤ = 0 := by induction X <;> rfl
@[simp] lemma bothEnds_top' (X : EReal) : bothEnds ⊤ X = 0 := rfl
@[simp] lemma bothEnds_bot' (X : EReal) : bothEnds X ⊥ = 0 := by induction X <;> rfl
@[simp] lemma termsIn_coe (μ b u v : ℝ) : termsIn μ b (u : EReal) (v : EReal) = μ + J u v b - zeta (μ + b * u) - zeta (μ + b * v) := rfl
@[simp] lemma termsIn_bot (μ b v : ℝ) : termsIn μ b ⊥ (v : EReal) = μ + b * v - zeta (μ + b * v) := rfl
@[simp] lemma termsIn_top (μ b u : ℝ) : termsIn μ b (u : EReal) ⊤ = -zeta (μ + b * u) := rfl
@[simp] lemma termsIn_all (μ b : ℝ) : termsIn μ b ⊥ ⊤ = 0 := rfl

/-- The log of any chance of the logistic law. -/
lemma log_chance {μ b : ℝ} (hb : 0 < b) {A B : EReal} (hAB : A < B) : log (chanceIn logisF μ b A B) = bothEnds A B * log b + termsIn μ b A B := by
  induction A with
  | bot => induction B with
    | bot => exact absurd hAB (lt_irrefl _)
    | top => simp [chanceIn]
    | coe v => rw [log_from_start]; simp
  | top => exact absurd hAB (not_lt.2 le_top)
  | coe u => induction B with
    | bot => exact absurd hAB (not_lt.2 bot_le)
    | top => rw [log_to_end]; simp
    | coe v => rw [log_between hb (EReal.coe_lt_coe_iff.1 hAB)]; simp only [bothEnds_coe, termsIn_coe]; push_cast; ring

/-- **Lemma 4** of truncated_regressions.rst. What a row adds, for the logistic law: `log b` with the weight 0 or 1, and the terms of its range (or age) less those of its window. -/
theorem logistic_row {row : LineRow} (hr : row.Legal) {b : ℝ} (hb : 0 < b) (μ : ℝ) :
    rowTerm logisF logisDens row μ b = logsOf row * log b +
      ((match row.seen with
        | .at s => μ + b * s - 2 * zeta (μ + b * s)
        | .within A B => termsIn μ b A B) - termsIn μ b row.l row.r) ∧ (logsOf row = 0 ∨ logsOf row = 1) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, h⟩ := hr
  cases seen with
  | «at» s =>
    obtain ⟨h1, h2⟩ : l < s ∧ (s : EReal) ≤ r := h
    constructor
    · simp only [rowTerm, logsOf]
      rw [log_density hb, log_chance hb (h1.trans_le h2)]; push_cast; ring
    · simp only [logsOf]
      induction l with
      | bot => simp
      | top => simp
      | coe u => induction r with
        | bot => simp
        | top => simp
        | coe v => simp
  | within A B =>
    obtain ⟨h1, h2, h3⟩ : l ≤ A ∧ A < B ∧ B ≤ r := h
    constructor
    · simp only [rowTerm, logsOf]
      rw [log_chance hb h2, log_chance hb ((h1.trans_lt h2).trans_le h3)]; push_cast; ring
    · -- a window with two finite ends has a range with two
      simp only [logsOf]
      have fin : ∀ X Y : EReal, X < Y → (bothEnds X Y = 1 ↔ X ≠ ⊥ ∧ Y ≠ ⊤) ∧ (bothEnds X Y = 0 ∨ bothEnds X Y = 1) := fun X Y hXY => by
        induction X with
        | bot => simp
        | top => exact absurd hXY (not_lt.2 le_top)
        | coe u => induction Y with
          | bot => exact absurd hXY (not_lt.2 bot_le)
          | top => simp
          | coe v => simp
      obtain ⟨a1, a2⟩ := fin A B h2
      obtain ⟨c1, c2⟩ := fin l r ((h1.trans_lt h2).trans_le h3)
      rcases c2 with c | c
      · rw [c]; rcases a2 with a | a <;> simp [a]
      · obtain ⟨d1, d2⟩ := c1.1 c
        have : bothEnds A B = 1 := a1.2 ⟨fun e => d1 (le_bot_iff.1 (e ▸ h1)), fun e => d2 (top_le_iff.1 (e ▸ h3))⟩
        rw [this, c]; simp

/-! ## The ceilings of the parts -/

lemma zeta_slopes (z : ℝ) : HasDerivAt zeta (logisF z) z ∧ HasDerivAt logisF (logisDens z) z ∧ 0 < logisDens z := by
  have L := GeneralLogConcave.logistic_law
  refine ⟨?_, L.density z, L.pos z⟩
  have := ((hasDerivAt_exp z).const_add 1).log (by positivity)
  rw [logisF_eq]; exact this

lemma zeta_continuous : Continuous zeta := continuous_iff_continuousAt.2 fun z => (zeta_slopes z).1.continuousAt

lemma zeta_convex : StrictConvexOn ℝ univ zeta := by
  have m : StrictMono logisF := GeneralLogConcave.logistic_law.strictMono
  refine StrictMonoOn.strictConvexOn_of_deriv convex_univ zeta_continuous.continuousOn fun x _ y _ hxy => ?_
  rw [(zeta_slopes x).1.deriv, (zeta_slopes y).1.deriv]; exact m hxy

/-- `-ζ(z) ≤ -p z + p log p + q log q` for every `p` from 0 to 1, with equality for some `p`: `ζ(z)` is the largest value of `p z - p log p - q log q`. (`0 log 0` is 0.) -/
theorem zeta_is_largest (z : ℝ) : (∀ p ∈ Icc (0 : ℝ) 1, p * z - p * log p - (1 - p) * log (1 - p) ≤ zeta z) ∧
    ∃ p ∈ Icc (0 : ℝ) 1, p * z - p * log p - (1 - p) * log (1 - p) = zeta z := by
  have z0 : 0 < 1 + exp z := by positivity
  constructor
  · rintro p ⟨h0, h1⟩
    have big : z < zeta z := by rw [zeta, lt_log_iff_exp_lt z0]; linarith
    have pos : 0 < zeta z := log_pos (by linarith [exp_pos z])
    rcases h0.eq_or_lt with rfl | h0
    · simpa using pos.le
    rcases h1.eq_or_lt with rfl | h1
    · simpa using big.le
    have q0 : 0 < 1 - p := by linarith
    -- the log of a mix is above the mix of the logs
    have c := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (div_pos (exp_pos z) h0)) (mem_Ioi.2 (div_pos one_pos q0)) h0.le q0.le (by ring)
    simp only [smul_eq_mul] at c
    rw [log_div (exp_pos z).ne' h0.ne', log_exp, log_div one_ne_zero q0.ne', log_one] at c
    have e : p * (exp z / p) + (1 - p) * (1 / (1 - p)) = 1 + exp z := by field_simp; ring
    rw [e] at c; unfold zeta; linarith
  · refine ⟨logisF z, ⟨?_, ?_⟩, ?_⟩
    · rw [logisF_eq]; positivity
    · rw [logisF_eq, div_le_one z0]; linarith
    · have e : 1 - logisF z = 1 / (1 + exp z) := by rw [logisF_eq]; field_simp; ring
      rw [e, logisF_eq, log_div (exp_pos z).ne' z0.ne', log_exp, log_div one_ne_zero z0.ne', log_one, zeta]; field_simp; ring

/-- The steepest slope of `ζ` along a direction in which `z` grows at the speed `y` is `max(y, 0)`. -/
theorem zeta_steepest (y u : ℝ) : Tendsto (fun t : ℝ => zeta (u + t * y) / t) atTop (𝓝 (max y 0)) := by
  -- `max(z, 0) ≤ ζ(z) ≤ max(z, 0) + log 2`
  have lo : ∀ z, max z 0 ≤ zeta z := fun z => by
    have a : 0 ≤ zeta z := log_nonneg (by linarith [exp_pos z])
    have b : z ≤ zeta z := by rw [zeta, le_log_iff_exp_le (by positivity)]; linarith
    exact max_le b a
  have hi : ∀ z, zeta z ≤ max z 0 + log 2 := fun z => by
    have h2 : (0 : ℝ) < 2 := two_pos
    rw [zeta, log_le_iff_le_exp (by positivity), exp_add, exp_log h2]
    have a : 1 ≤ exp (max z 0) := one_le_exp (le_max_right _ _)
    have b : exp z ≤ exp (max z 0) := exp_le_exp.2 (le_max_left _ _)
    linarith
  have base : Tendsto (fun t : ℝ => max (u + t * y) 0 / t) atTop (𝓝 (max y 0)) := by
    have a : Tendsto (fun t : ℝ => max (u / t + y) 0) atTop (𝓝 (max (0 + y) 0)) :=
      ((tendsto_const_nhds.div_atTop tendsto_id).add_const y).max tendsto_const_nhds
    rw [zero_add] at a
    refine a.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with t ht
    have e : (u + t * y) / t = u / t + y := by field_simp
    rw [← e, show (0 : ℝ) = 0 / t by simp, max_div_div_right ht.le]; simp
  have up : Tendsto (fun t : ℝ => max (u + t * y) 0 / t + log 2 / t) atTop (𝓝 (max y 0 + 0)) := base.add (tendsto_const_nhds.div_atTop tendsto_id)
  rw [add_zero] at up
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' base up ?_ ?_
  · filter_upwards [eventually_gt_atTop 0] with t ht using div_le_div_of_nonneg_right (lo _) ht.le
  · filter_upwards [eventually_gt_atTop 0] with t ht
    rw [← add_div]; exact div_le_div_of_nonneg_right (hi _) ht.le

section ceilings
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {c : Cell E} {M : Set E}

/-- `-ζ` of a linear number: the ceiling with any `p` from 0 to 1. -/
theorem neg_zeta_ceiling (z : E →L[ℝ] ℝ) {p : ℝ} (hp : p ∈ Icc (0 : ℝ) 1) :
    IsCeiling c M (fun θ => -zeta (z θ)) (fun j => -p * z (c.P j) + (p * log p + (1 - p) * log (1 - p))) fun k => -p * z (c.D k) := by
  intro w w' hw _
  have a := (zeta_is_largest (z (c.at w w'))).1 p hp
  have e : z (c.at w w') = ∑ j, w j * z (c.P j) + ∑ k, w' k * z (c.D k) := by simp [Cell.at]
  have e1 : ∑ j, w j * (-p * z (c.P j) + (p * log p + (1 - p) * log (1 - p))) = -p * ∑ j, w j * z (c.P j) + (p * log p + (1 - p) * log (1 - p)) := by
    have : ∀ j, w j * (-p * z (c.P j) + (p * log p + (1 - p) * log (1 - p))) = -p * (w j * z (c.P j)) + w j * (p * log p + (1 - p) * log (1 - p)) := fun j => by ring
    simp only [this, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hw.one, one_mul]
  have e2 : ∑ k, w' k * (-p * z (c.D k)) = -p * ∑ k, w' k * z (c.D k) := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring
  rw [e1, e2]; rw [e] at a
  show -zeta (z (c.at w w')) ≤ _
  rw [e]; linarith

/-- `ζ` of a linear number: its values at the points, and `max(z, 0)` along the directions. -/
theorem zeta_ceiling (z : E →L[ℝ] ℝ) : IsCeiling c M (fun θ => zeta (z θ)) (fun j => zeta (z (c.P j))) fun k => max (z (c.D k)) 0 :=
  corner_ceiling zeta_convex.convexOn zeta_continuous z (s := fun y => max y 0) fun _ u => zeta_steepest _ u

/-- `J_AB(b)`: its values at the points, `b = 0` included, and `B b` along the directions. -/
theorem J_ceiling {A B : ℝ} (hAB : A < B) (b : E →L[ℝ] ℝ) (hd : ∀ k, 0 ≤ b (c.D k)) :
    IsCeiling c M (fun θ => J A B (b θ)) (fun j => J A B (b (c.P j))) fun k => B * b (c.D k) :=
  corner_ceiling (J_convex hAB).convexOn (J_continuous hAB) b (s := fun y => B * y) fun k u => J_steepest hAB (hd k) u

/-- `-J_AB(b)`: the tangent at any `b0`. -/
theorem neg_J_ceiling {A B : ℝ} (hAB : A < B) (b : E →L[ℝ] ℝ) (b0 : ℝ) :
    IsCeiling c M (fun θ => -J A B (b θ)) (fun j => -J A B b0 + -meanIn A B b0 * (b (c.P j) - b0)) fun k => -meanIn A B b0 * b (c.D k) :=
  tangent_ceiling (f := fun b => -J A B b) (J_convex hAB).convexOn.neg b (fun _ _ _ => mem_univ _) (mem_univ b0) (J_slopes hAB b0).1.neg

/-- `log b`: the tangent at any `b0 > 0`, at the members of the model. -/
theorem log_shape_ceiling (b : E →L[ℝ] ℝ) {b0 : ℝ} (h0 : 0 < b0) :
    IsCeiling c (Members b) (fun θ => log (b θ)) (fun j => log b0 + b0⁻¹ * (b (c.P j) - b0)) fun k => b0⁻¹ * b (c.D k) :=
  tangent_ceiling strictConcaveOn_log_Ioi.concaveOn b (fun _ _ h => h) h0 (hasDerivAt_log h0.ne')

/-- A linear function is its own ceiling. -/
theorem linear_ceiling (z : E →L[ℝ] ℝ) : IsCeiling c M z (fun j => z (c.P j)) fun k => z (c.D k) := fun w w' _ _ => by simp [Cell.at]

/-- What is at most a number and a linear function has that for a ceiling. -/
lemma line_ceiling {g : E → ℝ} (L : E →L[ℝ] ℝ) (a : ℝ) (h : ∀ θ ∈ c.set, θ ∈ M → g θ ≤ a + L θ) : IsCeiling c M g (fun j => a + L (c.P j)) fun k => L (c.D k) := by
  intro w w' hw hM
  refine (h _ ⟨w, w', hw, rfl⟩ hM).trans (le_of_eq ?_)
  have e : L (c.at w w') = ∑ j, w j * L (c.P j) + ∑ k, w' k * L (c.D k) := by simp [Cell.at]
  have e1 : ∑ j, w j * (a + L (c.P j)) = a + ∑ j, w j * L (c.P j) := by simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hw.one, one_mul]
  rw [e, e1]; ring

end ceilings

end Surpyval.TruncatedRegressions

#print axioms Surpyval.TruncatedRegressions.logistic_row
#print axioms Surpyval.TruncatedRegressions.zeta_is_largest
#print axioms Surpyval.TruncatedRegressions.neg_zeta_ceiling
#print axioms Surpyval.TruncatedRegressions.zeta_ceiling
#print axioms Surpyval.TruncatedRegressions.J_ceiling
#print axioms Surpyval.TruncatedRegressions.neg_J_ceiling
#print axioms Surpyval.TruncatedRegressions.log_shape_ceiling
