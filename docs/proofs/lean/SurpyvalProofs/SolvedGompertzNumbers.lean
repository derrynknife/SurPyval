import SurpyvalProofs.SolvedGompertzCeiling
import SurpyvalProofs.SolvedManyPeaksNumbers

/-!
# The numbers of Lemma 1 (c) of the page on the solved Gompertz

`docs/proofs/solved_gompertz.rst`, Lemma 1 (c): `numbers_near_tangent_gomp`, for rows with an exact failure in a window without an end, at every shape, with no `1 / b₀` in the numbers. As on the page the unit of the ages is such that every finite end is within 1/2 of one age, `o` (`Within`).

The rate is held at the age `o`: `c = k exp (b o)`. Then the hazard of a stretch is `c` times the integral of `exp (b (t - o))`, whose log has a slope of at most 1/2 in size in `b`, and a second one of at most 1/4.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.SolvedGompertzNumbers

open SolvedGompertzRows SolvedGompertzCeiling SolvedManyPeaksCeiling SolvedManyPeaksBest SolvedManyPeaksBend SolvedManyPeaksRows SolvedManyPeaksNumbers SolvedManyPeaksRate

variable {rows : List Row} {row : Row} {o b c p q : ℝ}

/-- Every finite end is within 1/2 of the age `o`. -/
def Within (o : ℝ) (rows : List Row) : Prop :=
  ∀ row ∈ rows, |row.l - o| ≤ 1 / 2 ∧ |row.aliveAt - o| ≤ 1 / 2 ∧ (∀ q : ℝ, row.goneBy = q → |q - o| ≤ 1 / 2) ∧ ∀ r : ℝ, row.r = r → |r - o| ≤ 1 / 2

/-- The integral of `(t - o) ^ j exp (b (t - o))` from `p` to `q`. -/
noncomputable def mom (o : ℝ) (j : ℕ) (p q b : ℝ) : ℝ := ∫ t in p..q, (t - o) ^ j * exp (b * (t - o))

lemma mom_int (o : ℝ) (j : ℕ) (p q b : ℝ) : IntervalIntegrable (fun t => (t - o) ^ j * exp (b * (t - o))) volume p q :=
  (by fun_prop : Continuous fun t => (t - o) ^ j * exp (b * (t - o))).intervalIntegrable _ _

lemma mom_deriv (o : ℝ) (j : ℕ) (p q b : ℝ) : HasDerivAt (mom o j p q) (mom o (j + 1) p q b) b := by
  refine (intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (F := fun b t => (t - o) ^ j * exp (b * (t - o)))
    (F' := fun b t => (t - o) ^ (j + 1) * exp (b * (t - o))) (bound := fun t => |(t - o) ^ (j + 1)| * exp ((|b| + 1) * |t - o|)) (Metric.ball_mem_nhds b one_pos)
    (Eventually.of_forall fun x => (by fun_prop : Continuous fun t => (t - o) ^ j * exp (x * (t - o))).aestronglyMeasurable) (mom_int o j p q b)
    (by fun_prop : Continuous fun t => (t - o) ^ (j + 1) * exp (b * (t - o))).aestronglyMeasurable (ae_of_all _ fun t _ x hx => ?_)
    ((by fun_prop : Continuous fun t => |(t - o) ^ (j + 1)| * exp ((|b| + 1) * |t - o|)).intervalIntegrable _ _) (ae_of_all _ fun t _ x _ => ?_)).2
  · rw [norm_mul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos (exp_pos _)]
    refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (abs_nonneg _)
    refine (le_abs_self _).trans ?_
    rw [abs_mul]
    refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
    rw [Metric.mem_ball, Real.dist_eq] at hx
    have := abs_add_le b (x - b)
    rw [add_sub_cancel] at this; linarith
  · refine ((((hasDerivAt_id x).mul_const (t - o)).exp).const_mul ((t - o) ^ j)).congr_deriv ?_
    simp only [id]; ring

/-- The integral itself, from that of `exp (b t)`. -/
lemma mom_zero (o p q b : ℝ) : mom o 0 p q b = exp (-(b * o)) * spanOf p q b := by
  unfold mom spanOf
  rw [← intervalIntegral.integral_eq_sub_of_hasDerivAt (fun y _ => grown_deriv b y) ((by fun_prop : Continuous fun y => exp (b * y)).intervalIntegrable _ _), ← intervalIntegral.integral_const_mul]
  refine intervalIntegral.integral_congr fun t _ => ?_
  simp only [pow_zero, one_mul]; rw [← exp_add]; congr 1; ring

lemma mom_pos (o : ℝ) (h : p < q) (b : ℝ) : 0 < mom o 0 p q b := by rw [mom_zero]; exact mul_pos (exp_pos _) (span_pos h b)

lemma in_reach (hp : |p - o| ≤ 1 / 2) (hq : |q - o| ≤ 1 / 2) {t : ℝ} (ht : t ∈ Icc p q) : -(1 / 2) ≤ t - o ∧ t - o ≤ 1 / 2 := by
  have := abs_le.mp hp; have := abs_le.mp hq
  constructor <;> linarith [ht.1, ht.2]

lemma mom_first (h : p ≤ q) (hp : |p - o| ≤ 1 / 2) (hq : |q - o| ≤ 1 / 2) (b : ℝ) : |mom o 1 p q b| ≤ 1 / 2 * mom o 0 p q b := by
  have lo : ∫ t in p..q, -(1 / 2) * ((t - o) ^ 0 * exp (b * (t - o))) ≤ mom o 1 p q b :=
    intervalIntegral.integral_mono_on h ((mom_int o 0 p q b).const_mul _) (mom_int o 1 p q b) fun t ht => by
      rw [pow_zero, one_mul, pow_one]; exact mul_le_mul_of_nonneg_right (in_reach hp hq ht).1 (exp_pos _).le
  have hi : mom o 1 p q b ≤ ∫ t in p..q, 1 / 2 * ((t - o) ^ 0 * exp (b * (t - o))) :=
    intervalIntegral.integral_mono_on h (mom_int o 1 p q b) ((mom_int o 0 p q b).const_mul _) fun t ht => by
      rw [pow_zero, one_mul, pow_one]; exact mul_le_mul_of_nonneg_right (in_reach hp hq ht).2 (exp_pos _).le
  rw [intervalIntegral.integral_const_mul] at lo hi
  change -(1 / 2) * mom o 0 p q b ≤ _ at lo
  change _ ≤ 1 / 2 * mom o 0 p q b at hi
  rw [abs_le]; constructor <;> linarith

lemma mom_second (h : p ≤ q) (hp : |p - o| ≤ 1 / 2) (hq : |q - o| ≤ 1 / 2) (b : ℝ) : 0 ≤ mom o 2 p q b ∧ mom o 2 p q b ≤ 1 / 4 * mom o 0 p q b := by
  constructor
  · exact intervalIntegral.integral_nonneg h fun t _ => by positivity
  · have hi : mom o 2 p q b ≤ ∫ t in p..q, 1 / 4 * ((t - o) ^ 0 * exp (b * (t - o))) :=
      intervalIntegral.integral_mono_on h (mom_int o 2 p q b) ((mom_int o 0 p q b).const_mul _) fun t ht => by
        rw [pow_zero, one_mul]
        obtain ⟨h₁, h₂⟩ := in_reach hp hq ht
        exact mul_le_mul_of_nonneg_right (by nlinarith) (exp_pos _).le
    rwa [intervalIntegral.integral_const_mul] at hi

/-- Over a way `w` in the shape the integral grows by a factor of at most `exp (w / 2)`. -/
lemma mom_grows (h : p ≤ q) (hp : |p - o| ≤ 1 / 2) (hq : |q - o| ≤ 1 / 2) (b m : ℝ) : mom o 0 p q b ≤ exp (|b - m| / 2) * mom o 0 p q m := by
  unfold mom
  rw [← intervalIntegral.integral_const_mul]
  refine intervalIntegral.integral_mono_on h (mom_int o 0 p q b) ((mom_int o 0 p q m).const_mul _) fun t ht => ?_
  rw [pow_zero, one_mul, one_mul, ← exp_add]
  refine exp_le_exp.mpr ?_
  have h₁ := in_reach hp hq ht
  have h₂ : (b - m) * (t - o) ≤ |b - m| * (1 / 2) := by
    refine (le_abs_self _).trans ?_
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left (abs_le.mpr h₁) (abs_nonneg _)
  linarith

/-- The mean of `t - o` in a stretch. -/
noncomputable def meanOf (o p q b : ℝ) : ℝ := mom o 1 p q b / mom o 0 p q b
/-- Its variance. -/
noncomputable def varOf (o p q b : ℝ) : ℝ := mom o 2 p q b / mom o 0 p q b - meanOf o p q b ^ 2

lemma mean_deriv (o : ℝ) (h : p < q) (b : ℝ) : HasDerivAt (meanOf o p q) (varOf o p q b) b := by
  have h0 := (mom_pos o h b).ne'
  refine ((mom_deriv o 1 p q b).div (mom_deriv o 0 p q b) h0).congr_deriv ?_
  unfold varOf meanOf; norm_num; field_simp

lemma mean_small (h : p < q) (hp : |p - o| ≤ 1 / 2) (hq : |q - o| ≤ 1 / 2) (b : ℝ) : |meanOf o p q b| ≤ 1 / 2 ∧ |varOf o p q b| ≤ 1 / 4 ∧ meanOf o p q b ^ 2 ≤ 1 / 4 := by
  have h0 := mom_pos o h b
  have h₁ : |meanOf o p q b| ≤ 1 / 2 := by unfold meanOf; rw [abs_div, abs_of_pos h0, div_le_iff₀ h0]; exact mom_first h.le hp hq b
  have h₂ : meanOf o p q b ^ 2 ≤ 1 / 4 := by rw [← sq_abs]; nlinarith [abs_nonneg (meanOf o p q b)]
  obtain ⟨a, b'⟩ := mom_second h.le hp hq b
  have h₃ : 0 ≤ mom o 2 p q b / mom o 0 p q b := by positivity
  have h₄ : mom o 2 p q b / mom o 0 p q b ≤ 1 / 4 := by rw [div_le_iff₀ h0]; exact b'
  refine ⟨h₁, ?_, h₂⟩
  unfold varOf; rw [abs_le]; constructor <;> linarith [sq_nonneg (meanOf o p q b)]

/-! ## A row on the line at a held rate at the age `o` -/

lemma onEnd_congr {F G : ℝ → ℝ} {q : WithTop ℝ} (h : ∀ x : ℝ, q = x → F x = G x) : onEnd F q = onEnd G q := by
  induction q with
  | top => rfl
  | coe q => exact h q rfl

noncomputable def onValue (o c : ℝ) (row : Row) (b : ℝ) : ℝ :=
  row.n * (row.exact * (log c + b * (row.aliveAt - o)) - c * mom o 0 row.l row.aliveAt b + onEnd (fun q => log (1 - exp (-(c * mom o 0 row.aliveAt q b)))) row.goneBy -
    onEnd (fun r => log (1 - exp (-(c * mom o 0 row.l r b)))) row.r)
noncomputable def onSlope (o c : ℝ) (row : Row) (b : ℝ) : ℝ :=
  row.n * (row.exact * (row.aliveAt - o) - c * mom o 1 row.l row.aliveAt b + onEnd (fun q => etaOf (c * mom o 0 row.aliveAt q b) * meanOf o row.aliveAt q b) row.goneBy -
    onEnd (fun r => etaOf (c * mom o 0 row.l r b) * meanOf o row.l r b) row.r)
noncomputable def onBend (o c : ℝ) (row : Row) (b : ℝ) : ℝ :=
  row.n * (0 - c * mom o 2 row.l row.aliveAt b + onEnd (fun q => bendPart (c * mom o 0 row.aliveAt q b) (meanOf o row.aliveAt q b) (varOf o row.aliveAt q b)) row.goneBy -
    onEnd (fun r => bendPart (c * mom o 0 row.l r b) (meanOf o row.l r b) (varOf o row.l r b)) row.r)
noncomputable def onRate (o c : ℝ) (row : Row) (b : ℝ) : ℝ :=
  row.n * (row.exact - c * mom o 0 row.l row.aliveAt b + onEnd (fun q => etaOf (c * mom o 0 row.aliveAt q b)) row.goneBy - onEnd (fun r => etaOf (c * mom o 0 row.l r b)) row.r)
noncomputable def onRateMoves (o c : ℝ) (row : Row) (b : ℝ) : ℝ :=
  row.n * (0 - c * mom o 1 row.l row.aliveAt b +
    onEnd (fun q => etaOf (c * mom o 0 row.aliveAt q b) * (1 - c * mom o 0 row.aliveAt q b - etaOf (c * mom o 0 row.aliveAt q b)) * meanOf o row.aliveAt q b) row.goneBy -
    onEnd (fun r => etaOf (c * mom o 0 row.l r b) * (1 - c * mom o 0 row.l r b - etaOf (c * mom o 0 row.l r b)) * meanOf o row.l r b) row.r)

/-- They are the value and the slope in the rate of the stretched row, at the rate `c exp (-(b o))`. -/
lemma line_same (o : ℝ) (hc : 0 < c) (row : Row) (b : ℝ) :
    onValue o c row b = (stretched b row).valueAt 1 (c * exp (-(b * o))) + b * (row.n * (row.exact * row.aliveAt)) ∧ onRate o c row b = (stretched b row).inRate 1 (c * exp (-(b * o))) := by
  obtain ⟨e1, e2, e3, e4, e5, e6⟩ := stretched_parts b row
  unfold onValue onRate Row.valueAt Row.inRate
  simp only [e1, e2, e3, e4, e5, e6, onEnd_age, span_haz, mom_zero, mul_assoc, log_mul hc.ne' (exp_pos _).ne', log_exp]
  constructor
  · ring
  · trivial

section Slopes

lemma eta_line (hc : 0 < c) (h : p < q) (b : ℝ) : HasDerivAt (fun b => etaOf (c * mom o 0 p q b))
    (etaOf (c * mom o 0 p q b) * (1 - c * mom o 0 p q b - etaOf (c * mom o 0 p q b)) * meanOf o p q b) b := by
  have h0 := mom_pos o h b
  refine (HasDerivAt.comp b (hasDeriv_etaOf (z := c * mom o 0 p q b) (mul_pos hc h0)) ((mom_deriv o 0 p q b).const_mul c)).congr_deriv ?_
  unfold meanOf
  have := h0.ne'
  norm_num; field_simp

lemma fail_line (hc : 0 < c) (h : p < q) (b : ℝ) : HasDerivAt (fun b => log (1 - exp (-(c * mom o 0 p q b)))) (etaOf (c * mom o 0 p q b) * meanOf o p q b) b := by
  have h0 := mom_pos o h b
  refine (HasDerivAt.comp b (hasDeriv_logFail (z := c * mom o 0 p q b) (mul_pos hc h0)) ((mom_deriv o 0 p q b).const_mul c)).congr_deriv ?_
  unfold meanOf
  have := h0.ne'
  norm_num; field_simp

lemma row_derivs (h : row.Legal) (hc : 0 < c) (b : ℝ) : HasDerivAt (onValue o c row) (onSlope o c row b) b ∧ HasDerivAt (onSlope o c row) (onBend o c row b) b ∧
    HasDerivAt (onRate o c row) (onRateMoves o c row b) b := by
  obtain ⟨-, hl, hla, hag, hlr, -⟩ := row.parts h
  have g := fun (q : ℝ) (hq : row.goneBy = q) => (WithTop.coe_lt_coe.mp (hq ▸ hag) : row.aliveAt < q)
  have w := fun (r : ℝ) (hr : row.r = r) => (WithTop.coe_lt_coe.mp (hr ▸ hlr) : row.l < r)
  have both : ∀ {p q : ℝ}, p < q → HasDerivAt (fun b => etaOf (c * mom o 0 p q b) * meanOf o p q b) (bendPart (c * mom o 0 p q b) (meanOf o p q b) (varOf o p q b)) b := fun hpq => by
    refine ((eta_line hc hpq b).mul (mean_deriv o hpq b)).congr_deriv ?_
    unfold bendPart; ring
  have hx : HasDerivAt (fun b => row.exact * (log c + b * (row.aliveAt - o))) (row.exact * (row.aliveAt - o)) b := by
    refine ((((hasDerivAt_id b).mul_const (row.aliveAt - o)).const_add (log c)).const_mul row.exact).congr_deriv ?_
    ring
  refine ⟨?_, ?_, ?_⟩
  · exact (((hx.sub ((mom_deriv o 0 _ _ b).const_mul c)).add (hasDeriv_onEnd (F := fun b q => log (1 - exp (-(c * mom o 0 row.aliveAt q b))))
      (G := fun b q => etaOf (c * mom o 0 row.aliveAt q b) * meanOf o row.aliveAt q b) fun q hq => fail_line hc (g q hq) b)).sub
      (hasDeriv_onEnd (F := fun b r => log (1 - exp (-(c * mom o 0 row.l r b)))) (G := fun b r => etaOf (c * mom o 0 row.l r b) * meanOf o row.l r b) fun r hr => fail_line hc (w r hr) b)).const_mul row.n
  · exact ((((hasDerivAt_const b (row.exact * (row.aliveAt - o))).sub ((mom_deriv o 1 _ _ b).const_mul c)).add (hasDeriv_onEnd (F := fun b q => etaOf (c * mom o 0 row.aliveAt q b) * meanOf o row.aliveAt q b)
      (G := fun b q => bendPart (c * mom o 0 row.aliveAt q b) (meanOf o row.aliveAt q b) (varOf o row.aliveAt q b)) fun q hq => both (g q hq))).sub
      (hasDeriv_onEnd (F := fun b r => etaOf (c * mom o 0 row.l r b) * meanOf o row.l r b) (G := fun b r => bendPart (c * mom o 0 row.l r b) (meanOf o row.l r b) (varOf o row.l r b)) fun r hr => both (w r hr))).const_mul row.n
  · exact ((((hasDerivAt_const b row.exact).sub ((mom_deriv o 0 _ _ b).const_mul c)).add (hasDeriv_onEnd (F := fun b q => etaOf (c * mom o 0 row.aliveAt q b))
      (G := fun b q => etaOf (c * mom o 0 row.aliveAt q b) * (1 - c * mom o 0 row.aliveAt q b - etaOf (c * mom o 0 row.aliveAt q b)) * meanOf o row.aliveAt q b) fun q hq => eta_line hc (g q hq) b)).sub
      (hasDeriv_onEnd (F := fun b r => etaOf (c * mom o 0 row.l r b)) (G := fun b r => etaOf (c * mom o 0 row.l r b) * (1 - c * mom o 0 row.l r b - etaOf (c * mom o 0 row.l r b)) * meanOf o row.l r b)
        fun r hr => eta_line hc (w r hr) b)).const_mul row.n

end Slopes

/-- Of one row: the bounds of its part of the second slopes at a held rate at the age `o`. -/
lemma row_small (h : row.Legal) (hs : |row.l - o| ≤ 1 / 2 ∧ |row.aliveAt - o| ≤ 1 / 2 ∧ (∀ q : ℝ, row.goneBy = q → |q - o| ≤ 1 / 2) ∧ ∀ r : ℝ, row.r = r → |r - o| ≤ 1 / 2)
    (hc : 0 < c) (b : ℝ) : |onBend o c row b| ≤ 1 / 2 * (row.n * (c * mom o 0 row.l row.aliveAt b) + 2 * (row.n * (row.exact + onEnd (fun _ => 1) row.goneBy))) ∧
      |onRateMoves o c row b| ≤ 1 / 2 * (row.n * (c * mom o 0 row.l row.aliveAt b) + 2 * (row.n * (row.exact + onEnd (fun _ => 1) row.goneBy))) := by
  obtain ⟨hn, hl, hla, hag, hlr, -⟩ := row.parts h
  obtain ⟨s₁, s₂, s₃, s₄⟩ := hs
  have alone := Row.alone_nonneg h
  have hex : 0 ≤ row.exact := by unfold Row.exact; split <;> norm_num
  have h1 := mom_first hla s₁ s₂ b
  have h2 := mom_second hla s₁ s₂ b
  have h0 : 0 ≤ mom o 0 row.l row.aliveAt b := by linarith [h2.1.trans h2.2]
  have k1 : |c * mom o 1 row.l row.aliveAt b| ≤ 1 / 2 * (c * mom o 0 row.l row.aliveAt b) := by
    rw [abs_mul, abs_of_pos hc]; linarith [mul_le_mul_of_nonneg_left h1 hc.le]
  have k2 : |c * mom o 2 row.l row.aliveAt b| ≤ 1 / 2 * (c * mom o 0 row.l row.aliveAt b) := by
    rw [abs_mul, abs_of_pos hc, abs_of_nonneg h2.1]; nlinarith [mul_le_mul_of_nonneg_left h2.2 hc.le, mul_nonneg hc.le h0]
  have part : ∀ {p q : ℝ}, p < q → |p - o| ≤ 1 / 2 → |q - o| ≤ 1 / 2 → |bendPart (c * mom o 0 p q b) (meanOf o p q b) (varOf o p q b)| ≤ 1 / 2 ∧
      |etaOf (c * mom o 0 p q b) * (1 - c * mom o 0 p q b - etaOf (c * mom o 0 p q b)) * meanOf o p q b| ≤ 1 / 2 := by
    intro p q hpq hp hq
    have hz := mul_pos hc (mom_pos o hpq b)
    obtain ⟨m₁, m₂, m₃⟩ := mean_small hpq hp hq b
    have e₁ := etaOf_pos hz
    have e₂ := etaOf_lt_one hz
    have e₃ := eta_rest hz
    constructor
    · unfold bendPart
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul _ (meanOf o p q b ^ 2), abs_mul, abs_of_pos e₁, abs_of_nonneg (sq_nonneg (meanOf o p q b))]
      have i₁ := mul_le_mul e₂.le m₂ (abs_nonneg _) zero_le_one
      have i₂ := mul_le_mul e₃ m₃ (sq_nonneg _) zero_le_one
      linarith
    · rw [abs_mul]
      have := mul_le_mul e₃ m₁ (abs_nonneg _) zero_le_one
      linarith
  have g := fun (q : ℝ) (hq : row.goneBy = q) => part (WithTop.coe_lt_coe.mp (hq ▸ hag)) s₂ (s₃ q hq)
  have w := fun (r : ℝ) (hr : row.r = r) => part (WithTop.coe_lt_coe.mp (hr ▸ hlr)) s₁ (s₄ r hr)
  have g₁ := onEnd_abs fun q hq => (g q hq).1
  have g₂ := onEnd_abs fun q hq => (g q hq).2
  have w₁ := onEnd_abs fun r hr => (w r hr).1
  have w₂ := onEnd_abs fun r hr => (w r hr).2
  have three : ∀ A B C : ℝ, |(0 - A + B - C)| ≤ |A| + |B| + |C| := fun A B C => by
    refine (abs_sub _ _).trans (add_le_add ((abs_add_le _ _).trans ?_) le_rfl); rw [zero_sub, abs_neg]
  constructor
  · rw [onBend, abs_mul, abs_of_pos hn]
    have := mul_le_mul_of_nonneg_left ((three _ _ _).trans (add_le_add (add_le_add k2 g₁) w₁)) hn.le
    nlinarith [mul_nonneg hn.le hex, mul_nonneg hn.le alone]
  · rw [onRateMoves, abs_mul, abs_of_pos hn]
    have := mul_le_mul_of_nonneg_left ((three _ _ _).trans (add_le_add (add_le_add k1 g₂) w₂)) hn.le
    nlinarith [mul_nonneg hn.le hex, mul_nonneg hn.le alone]

/-- The hazards before what is known, at a rate of 1 at the age `o`. -/
noncomputable def early (o : ℝ) (rows : List Row) (b : ℝ) : ℝ := sumRows rows fun row => row.n * mom o 0 row.l row.aliveAt b

lemma small (h : ∀ row ∈ rows, row.Legal) (hs : Within o rows) (hc : 0 < c) (b : ℝ) :
    |sumRows rows fun row => onBend o c row b| ≤ 1 / 2 * (c * early o rows b + 2 * allFound rows) ∧
      |sumRows rows fun row => onRateMoves o c row b| ≤ 1 / 2 * (c * early o rows b + 2 * allFound rows) := by
  have h₁ := abs_sumRows rows _ _ fun row hr => (row_small (h row hr) (hs row hr) hc b).1
  have h₂ := abs_sumRows rows _ _ fun row hr => (row_small (h row hr) (hs row hr) hc b).2
  rw [sumRows_lin rows (fun row => row.n * (c * mom o 0 row.l row.aliveAt b)) (fun row => row.n * (row.exact + onEnd (fun _ => 1) row.goneBy)),
    sumRows_factor rows (fun row => mom o 0 row.l row.aliveAt b) c] at h₁ h₂
  exact ⟨h₁, h₂⟩

lemma early_grows (h : ∀ row ∈ rows, row.Legal) (hs : Within o rows) {b m : ℝ} (hbm : |b - m| / 2 ≤ 5 / 36) : early o rows b ≤ 36 / 31 * early o rows m := by
  have e : 36 / 31 * early o rows m = sumRows rows fun row => row.n * (36 / 31 * mom o 0 row.l row.aliveAt m) := (sumRows_factor rows (fun row => mom o 0 row.l row.aliveAt m) (36 / 31)).symm
  rw [e, early]
  refine sumRows_le fun row hr => ?_
  obtain ⟨hn, hl, hla, -⟩ := row.parts (h row hr)
  obtain ⟨s₁, s₂, -⟩ := hs row hr
  refine mul_le_mul_of_nonneg_left ((mom_grows hla s₁ s₂ b m).trans ?_) hn.le
  have h0 : 0 ≤ mom o 0 row.l row.aliveAt m := by have := mom_second hla s₁ s₂ m; linarith [this.1.trans this.2]
  refine mul_le_mul_of_nonneg_right ((exp_le_exp.mpr hbm).trans ?_) h0
  have := add_one_le_exp (-(5 / 36 : ℝ))
  rw [exp_neg] at this
  have h₃ : (31 / 36 : ℝ) ≤ (exp (5 / 36))⁻¹ := by linarith
  have := inv_anti₀ (by norm_num) h₃
  rw [inv_inv] at this
  linarith

lemma openExact_same (rows : List Row) (b : ℝ) : openExact (rows.map (stretched b)) = openExact rows := by
  unfold openExact sumRows; rw [List.map_map]; congr 1
  refine List.map_congr_left fun row _ => ?_
  obtain ⟨e1, -, -, -, e5, e6⟩ := stretched_parts b row
  simp only [Function.comp, e1, e5, e6]
  have : ageOf b row.r = ⊤ ↔ row.r = ⊤ := by cases row.r with
    | top => simp [ageOf]
    | coe r => simp [ageOf]
  simp only [this]

/-- The likelihood on the line. -/
lemma line_two (h : ∀ row ∈ rows, row.Legal) (hc : 0 < c) (b : ℝ) : gTwo rows (b, c * exp (-(b * o))) = sumRows rows (fun row => onValue o c row b) ∧
    (sumRows (rows.map (stretched b)) fun row => row.valueAt 1 (c * exp (-(b * o)))) + b * sumAges rows = sumRows rows (fun row => onValue o c row b) ∧
    (sumRows (rows.map (stretched b)) fun row => row.inRate 1 (c * exp (-(b * o)))) = sumRows rows fun row => onRate o c row b := by
  have hk : 0 < c * exp (-(b * o)) := mul_pos hc (exp_pos _)
  have e₂ : (sumRows (rows.map (stretched b)) fun row => row.valueAt 1 (c * exp (-(b * o)))) + b * sumAges rows = sumRows rows fun row => onValue o c row b := by
    unfold sumRows sumAges
    rw [List.map_map, ← List.sum_map_mul_left, ← List.sum_map_add]
    exact congrArg _ (List.map_congr_left fun row _ => ((line_same o hc row b).1).symm)
  refine ⟨?_, e₂, ?_⟩
  · rw [gTwo_same, ← e₂, ← inTwo_eq (all_legal h b) one_pos hk, ← logLik_sumRows (all_legal h b) one_pos hk]; rfl
  · unfold sumRows
    rw [List.map_map]
    exact congrArg _ (List.map_congr_left fun row _ => ((line_same o hc row b).2).symm)

/-- **Lemma 1 (c)** of solved_gompertz.rst: with `N_X > 0` exact failures in windows without an end Lemma 1 (b) holds with `h₀ = N_X / (3.6 N_F)` and `C = N_F (2.4 + 6.5 N_F / N_X)`: at every shape `m` there is a best rate `k > 0`, and for all `b` within `h₀` of `m` the highest value is
within `C (b - m) ^ 2 / 2` of the tangent with the slope there. The unit of the ages is such that all finite ends are within 1/2 of one age. -/
theorem numbers_near_tangent_gomp (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (hs : Within o rows) (hX : 0 < openExact rows) (m : ℝ) :
    ∃ k, 0 < k ∧ IsLUB (gLik rows m '' Ioi 0) (gLik rows m k) ∧ gHighest rows m = gLik rows m k ∧ ∀ b, |b - m| ≤ openExact rows / (3.6 * allFound rows) →
      |gHighest rows b - (gHighest rows m + inShape (gTwo rows) (m, k) * (b - m))| ≤ allFound rows * (2.4 + 6.5 * (allFound rows / openExact rows)) / 2 * (b - m) ^ 2 := by
  set X := openExact rows with hX'
  set F := allFound rows with hF'
  have hXO : X ≤ openFound rows := (openExact_le h).1
  have hXF : X ≤ F := (openExact_le h).2
  have hF : 0 < F := hX.trans_le hXF
  have hO : openFound rows ≠ 0 := (hX.trans_le hXO).ne'
  -- a best rate at each shape
  have best : ∀ b, ∃ t, 0 < t ∧ IsLUB (gLik rows b '' Ioi 0) (gTwo rows (b, t)) := fun b => by
    obtain ⟨lo, hi, hdom, -, hb⟩ := rate_between_line h hD b b
    obtain ⟨t, ht, -, l⟩ := hb b (left_mem_Icc.mpr le_rfl)
    exact ⟨t, (hdom (show (b, t) ∈ Icc b b ×ˢ Icc lo hi from ⟨left_mem_Icc.mpr le_rfl, ht⟩)).resolve_left hO, l⟩
  obtain ⟨k, hk, lk⟩ := best m
  have dk : (m, k) ∈ gDomain rows := Or.inr hk
  have flat₀ : inRate (gTwo rows) (m, k) = 0 := by
    have hmax : IsLocalMax (fun k => gTwo rows (m, k)) k := by
      filter_upwards [Ioi_mem_nhds hk] with x hx
      rw [gTwo_eq h m hx]; exact lk.1 ⟨x, hx, rfl⟩
    exact hmax.hasDerivAt_eq_zero (gTwo_deriv h dk).1
  refine ⟨k, hk, gTwo_eq h m hk ▸ lk, (gTwo_eq h m hk ▸ lk.sSup_eq : gHighest rows m = _), fun b hbm => ?_⟩
  set c := k * exp (m * o) with hc'
  have hc : 0 < c := mul_pos hk (exp_pos _)
  have ck : c * exp (-(m * o)) = k := by rw [hc', mul_assoc, ← exp_add]; simp
  have flat : (sumRows rows fun row => onRate o c row m) = 0 := by
    rw [← (line_two h hc m).2.2, ck, ← inRate_rows (all_legal h m) one_pos hk, ← (rate_same h dk).1, flat₀, zero_mul]
  have hZ : c * early o rows m ≤ F := by
    have h₁ := slope_le (all_legal h m) one_pos hk
    rw [← (rate_same h dk).1, flat₀, zero_mul, allFound_same, before_same] at h₁
    have e : k * (rows.map fun row => row.n * spanOf row.l row.aliveAt m).sum = c * early o rows m := by
      unfold early sumRows
      rw [← List.sum_map_mul_left, ← List.sum_map_mul_left]
      refine congrArg _ (List.map_congr_left fun row _ => ?_)
      rw [mom_zero, ← ck]; ring
    rw [e] at h₁; linarith
  have hbm₁ : |b - m| * F ≤ 5 / 18 * X := by rw [le_div_iff₀ (by positivity)] at hbm; linarith
  have hbm₂ : |b - m| / 2 ≤ 5 / 36 := by
    have : |b - m| * F ≤ 5 / 18 * F := hbm₁.trans (by linarith)
    linarith [le_of_mul_le_mul_right this hF]
  have near : ∀ x ∈ Icc (min b m) (max b m), |x - m| ≤ |b - m| := by
    intro x hx
    rcases le_total b m with h' | h'
    · rw [min_eq_left h', max_eq_right h'] at hx
      rw [abs_of_nonpos (by linarith [hx.2]), abs_of_nonpos (by linarith)]; linarith [hx.1]
    · rw [min_eq_right h', max_eq_left h'] at hx
      rw [abs_of_nonneg (by linarith [hx.1]), abs_of_nonneg (by linarith)]; linarith [hx.2]
  have bounds : ∀ x ∈ Icc (min b m) (max b m), |sumRows rows fun row => onBend o c row x| ≤ 49 / 31 * F ∧ |sumRows rows fun row => onRateMoves o c row x| ≤ 49 / 31 * F := by
    intro x hx
    have g₁ := early_grows h hs (b := x) (m := m) (by linarith [near x hx])
    have g₂ : c * early o rows x ≤ 36 / 31 * F := by have := mul_le_mul_of_nonneg_left g₁ hc.le; linarith
    obtain ⟨h₁, h₂⟩ := small h hs hc x
    exact ⟨h₁.trans (by linarith), h₂.trans (by linarith)⟩
  have hmI : m ∈ Icc (min b m) (max b m) := ⟨min_le_right _ _, le_max_right _ _⟩
  have hbI : b ∈ Icc (min b m) (max b m) := ⟨min_le_left _ _, le_max_left _ _⟩
  have d₁ : ∀ x, HasDerivAt (fun x => sumRows rows fun row => onValue o c row x) (sumRows rows fun row => onSlope o c row x) x := fun x => hasDeriv_sumRows fun row hr => (row_derivs (h row hr) hc x).1
  have d₂ : ∀ x, HasDerivAt (fun x => sumRows rows fun row => onSlope o c row x) (sumRows rows fun row => onBend o c row x) x := fun x => hasDeriv_sumRows fun row hr => (row_derivs (h row hr) hc x).2.1
  have d₃ : ∀ x, HasDerivAt (fun x => sumRows rows fun row => onRate o c row x) (sumRows rows fun row => onRateMoves o c row x) x := fun x => hasDeriv_sumRows fun row hr => (row_derivs (h row hr) hc x).2.2
  -- the slope on the line is that in the shape: the one in the rate is 0
  have slope : inShape (gTwo rows) (m, k) = sumRows rows fun row => onSlope o c row m := by
    have hf := (((gTwo_smooth h).differentiableOn two_ne_zero).differentiableAt ((isOpen_gDomain rows).mem_nhds dk)).hasFDerivAt
    have hl : HasDerivAt (fun b => c * exp (-(b * o))) (c * (exp (-(m * o)) * -o)) m := by
      refine (((((hasDerivAt_id m).mul_const o).fun_neg).exp).const_mul c).congr_deriv ?_
      simp only [id]; ring
    have hf' : HasFDerivAt (gTwo rows) (fderiv ℝ (gTwo rows) (m, k)) (m, c * exp (-(m * o))) := by rw [ck]; exact hf
    have d := hf'.comp_hasDerivAt m ((hasDerivAt_id m).prodMk hl)
    have e : fderiv ℝ (gTwo rows) (m, k) (1, c * (exp (-(m * o)) * -o)) = inShape (gTwo rows) (m, k) := by
      have : ((1:ℝ), c * (exp (-(m * o)) * -o)) = (1, 0) + (c * (exp (-(m * o)) * -o)) • ((0:ℝ), (1:ℝ)) := by simp
      rw [this, map_add, map_smul]
      change _ + _ • inRate (gTwo rows) (m, k) = _
      rw [flat₀, smul_zero, add_zero]; rfl
    rw [← e]
    exact d.unique ((d₁ m).congr_of_eventuallyEq (Eventually.of_forall fun x => (line_two h hc x).1))
  have up := below_parabola (convex_Icc _ _) hmI hbI (fun x _ => d₁ x) (fun x _ => d₂ x) (fun x hx => (abs_le.mp (bounds x hx).1).2)
  have down := below_parabola (convex_Icc _ _) hmI hbI (fun x _ => (d₁ x).neg) (fun x _ => (d₂ x).neg) (K := 49 / 31 * F) (fun x hx => by linarith [(abs_le.mp (bounds x hx).1).1])
  simp only [Pi.neg_apply] at down
  have hS : |sumRows rows fun row => onRate o c row b| ≤ 49 / 31 * F * |b - m| := by
    have := moves_by (fun x _ => d₃ x) (fun x hx => (bounds x hx).2) hmI hbI
    rwa [flat, sub_zero] at this
  -- what a better rate adds
  set k' := c * exp (-(b * o)) with hk''
  have hk' : 0 < k' := mul_pos hc (exp_pos _)
  obtain ⟨-, val, rate⟩ := line_two (o := o) h hc b
  have gain : ∀ x, 0 < x → gTwo rows (b, x) ≤ (sumRows rows fun row => onValue o c row b) + 1291 / 1000 * (49 / 31 * F * |b - m|) ^ 2 / X := by
    intro x hx
    have hSS : |sumRows (rows.map (stretched b)) fun row => row.inRate 1 k'| ≤ 49 / 111 * openExact (rows.map (stretched b)) := by
      rw [rate, openExact_same]; exact hS.trans (by linarith)
    have g := gain_exact (all_legal h b) one_pos hk' (by rw [openExact_same]; exact hX) hSS (div_pos hx hk')
    rw [div_mul_cancel₀ _ hk'.ne', rate, openExact_same] at g
    rw [gTwo_same, ← inTwo_eq (all_legal h b) one_pos hx]
    have e : logLik (rows.map (stretched b)) (scaleAt 1 (x / 1)) 1 = sumRows (rows.map (stretched b)) fun row => row.valueAt 1 x := by
      rw [← logLik_sumRows (all_legal h b) one_pos hx]; rfl
    rw [e, ← val]
    have : (sumRows rows fun row => onRate o c row b) ^ 2 ≤ (49 / 31 * F * |b - m|) ^ 2 := by
      rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hS 2
    have : 1291 / 1000 * (sumRows rows fun row => onRate o c row b) ^ 2 / X ≤ 1291 / 1000 * (49 / 31 * F * |b - m|) ^ 2 / X := by gcongr
    linarith
  obtain ⟨t, ht, lt⟩ := best b
  have upper := gain t ht
  have lower : (sumRows rows fun row => onValue o c row b) ≤ gTwo rows (b, t) := by
    rw [← (line_two h hc b).1, gTwo_eq h b hk']; exact lt.1 ⟨k', hk', rfl⟩
  have e : 1291 / 1000 * (49 / 31 * F * |b - m|) ^ 2 / X = 1291 / 1000 * (49 / 31) ^ 2 * (F * (F / X)) * (b - m) ^ 2 := by
    rw [mul_pow, sq_abs]; field_simp
  rw [e] at upper
  have hA : 0 ≤ F * (b - m) ^ 2 := by positivity
  have hB : 0 ≤ F * (F / X) * (b - m) ^ 2 := by positivity
  have hm : gHighest rows m = sumRows rows fun row => onValue o c row m := by
    rw [← (line_two (o := o) h hc m).1, ck]; exact lk.sSup_eq
  have hb : gHighest rows b = gTwo rows (b, t) := lt.sSup_eq
  rw [hm, hb, slope, abs_le]
  constructor
  · nlinarith
  · nlinarith

end Surpyval.SolvedGompertzNumbers

#print axioms Surpyval.SolvedGompertzNumbers.numbers_near_tangent_gomp
