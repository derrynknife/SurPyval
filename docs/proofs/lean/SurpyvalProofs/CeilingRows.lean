import SurpyvalProofs.CeilingParts

/-!
# A ceiling over a strip of shapes, for any rows

Theorems 10a and 10b of `docs/proofs/counting_peaks.rst` for a Weibull, with rows of every kind in every window
(`ceiling_over_strip`): the numbers that SurPyval works out on a strip bound the log-likelihood there, for every scale.

`y` is the log of an age and the hazard is `k * exp (b * y)`, so `b` is the shape and `k / b` the rate `alpha ^ (-b)`. The hazard
that adds up from the age `p` to `q` is `k * hazSize p q b`. Its log moves with `b` at the rate `ageMean p q b`, the mean of `y`
from `p` to `q` under the weight `exp (b * y)`, and that rate at `ageVar p q b`, the variance. An age `p = 0` is the start of time.

The sums over the rows are those of the page: `valueAt` is `ℓ`, `alongLine` is `D`, `bendsAlong` is `D'`, `inRate` is `S`, `inRateMoves`
is `S'`, and `leastBend` is `μ`. The last section says how to bound their parts over a strip from its ends, or from its middle.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## A stretch of ages -/

/-- The integral of `exp (b * y)` over the log ages `y` from `log p` to `log q`. -/
noncomputable def hazSize (p q b : ℝ) : ℝ := (q ^ b - p ^ b) / b

/-- The mean of `y` there under the weight `exp (b * y)`; `log q - 1 / b` from the start of time. -/
noncomputable def ageMean (p q b : ℝ) : ℝ := (q ^ b * log q - p ^ b * log p) / (q ^ b - p ^ b) - 1 / b

/-- The variance there; `1 / b ^ 2` from the start of time. -/
noncomputable def ageVar (p q b : ℝ) : ℝ :=
  1 / b ^ 2 - q ^ b * p ^ b * (log q - log p) ^ 2 / (q ^ b - p ^ b) ^ 2

lemma hasDeriv_power {x b : ℝ} (hx : 0 ≤ x) (hb : 0 < b) :
    HasDerivAt (fun b : ℝ => x ^ b) (x ^ b * log x) b := by
  rcases hx.eq_or_lt with rfl | hx
  · rw [log_zero, mul_zero]
    refine (hasDerivAt_const b (0:ℝ)).congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds hb] with y hy
    exact zero_rpow (ne_of_gt hy)
  · simpa [mul_comm] using (hasStrictDerivAt_const_rpow hx b).hasDerivAt

section Stretch

variable {p q b : ℝ}

lemma power_gap (hp : 0 ≤ p) (hpq : p < q) (hb : 0 < b) : 0 < q ^ b - p ^ b :=
  sub_pos.mpr (rpow_lt_rpow hp hpq hb)

lemma hazSize_pos (hp : 0 ≤ p) (hpq : p < q) (hb : 0 < b) : 0 < hazSize p q b :=
  div_pos (power_gap hp hpq hb) hb

lemma hasDeriv_hazSize (hp : 0 ≤ p) (hpq : p < q) (hb : 0 < b) :
    HasDerivAt (hazSize p q) (hazSize p q b * ageMean p q b) b := by
  have h := ((hasDeriv_power (hp.trans hpq.le) hb).sub (hasDeriv_power hp hb)).div (hasDerivAt_id b) hb.ne'
  refine h.congr_deriv ?_
  have := (power_gap hp hpq hb).ne'
  unfold hazSize ageMean
  simp only [id, Pi.sub_apply]
  field_simp

lemma hasDeriv_ageMean (hp : 0 ≤ p) (hpq : p < q) (hb : 0 < b) :
    HasDerivAt (ageMean p q) (ageVar p q b) b := by
  have dq := hasDeriv_power (hp.trans hpq.le) hb
  have dp := hasDeriv_power hp hb
  have hg := (power_gap hp hpq hb).ne'
  have h := (((dq.mul_const (log q)).sub (dp.mul_const (log p))).div (dq.sub dp) hg).sub (hasDerivAt_inv hb.ne')
  refine (h.congr_deriv ?_).congr_of_eventuallyEq (Eventually.of_forall fun x => ?_)
  · unfold ageVar
    simp only [Pi.sub_apply]
    field_simp
    ring
  · simp only [ageMean, one_div, Pi.sub_apply, Pi.div_apply]

/-- `hazSize` and `ageMean` are the integrals they are said to be. -/
lemma hazSize_is (hp : 0 < p) (hpq : p < q) (hb : 0 < b) :
    ∫ y in (log p)..(log q), exp (b * y) = hazSize p q b := by
  have h : ∀ y ∈ uIcc (log p) (log q), HasDerivAt (fun y => exp (b * y) / b) (exp (b * y)) y := fun y _ => by
    have := (((hasDerivAt_id y).const_mul b).exp).div_const b
    refine this.congr_deriv ?_
    simp only [id]; field_simp
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h (Continuous.intervalIntegrable (by fun_prop) _ _)]
  unfold hazSize
  rw [rpow_def_of_pos (hp.trans hpq), rpow_def_of_pos hp, mul_comm b, mul_comm b]; ring

lemma ageMean_is (hp : 0 < p) (hpq : p < q) (hb : 0 < b) :
    ∫ y in (log p)..(log q), y * exp (b * y) = ageMean p q b * hazSize p q b := by
  have h : ∀ y ∈ uIcc (log p) (log q),
      HasDerivAt (fun y => (y / b - 1 / b ^ 2) * exp (b * y)) (y * exp (b * y)) y := fun y _ => by
    have h1 := ((hasDerivAt_id y).div_const b).sub_const (1 / b ^ 2)
    have := h1.mul (((hasDerivAt_id y).const_mul b).exp)
    refine this.congr_deriv ?_
    simp only [id]; field_simp; ring
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h (Continuous.intervalIntegrable (by fun_prop) _ _)]
  have := (power_gap hp.le hpq hb).ne'
  unfold hazSize ageMean
  rw [show exp (b * log q) = q ^ b by rw [rpow_def_of_pos (hp.trans hpq), mul_comm],
    show exp (b * log p) = p ^ b by rw [rpow_def_of_pos hp, mul_comm]]
  field_simp
  ring

/-- The variance, with `w` the length of the stretch on the log scale. -/
lemma ageVar_eq (hp : 0 < p) (hpq : p < q) (hb : 0 < b) :
    ageVar p q b = (log q - log p) ^ 2 * (chiOf (b * (log q - log p)) / (b * (log q - log p)) ^ 2) := by
  have hw : 0 < log q - log p := sub_pos.mpr (log_lt_log hp hpq)
  have hs := sinh_half_pos (mul_pos hb hw)
  have eq : q ^ b = exp (b * (log q + log p) / 2) * exp (b * (log q - log p) / 2) := by
    rw [rpow_def_of_pos (hp.trans hpq), ← exp_add]; ring_nf
  have ep : p ^ b = exp (b * (log q + log p) / 2) * exp (-(b * (log q - log p) / 2)) := by
    rw [rpow_def_of_pos hp, ← exp_add]; ring_nf
  have e1 : q ^ b - p ^ b = exp (b * (log q + log p) / 2) * (2 * sinh (b * (log q - log p) / 2)) := by
    rw [eq, ep, sinh_eq]; ring
  have e2 : q ^ b * p ^ b = exp (b * (log q + log p) / 2) ^ 2 := by
    have : exp (b * (log q - log p) / 2) * exp (-(b * (log q - log p) / 2)) = 1 := by
      rw [← exp_add]; simp
    rw [eq, ep]; linear_combination exp (b * (log q + log p) / 2) ^ 2 * this
  have h3 := (exp_pos (b * (log q + log p) / 2)).ne'
  unfold ageVar chiOf
  rw [e1, e2]
  field_simp

/-- From the start of time. -/
lemma ageMean_start (hq : 0 < q) (hb : 0 < b) : ageMean 0 q b = log q - 1 / b := by
  have := (rpow_pos_of_pos hq b).ne'
  unfold ageMean
  rw [zero_rpow hb.ne']; field_simp; ring

lemma ageVar_start (hb : 0 < b) : ageVar 0 q b = 1 / b ^ 2 := by
  unfold ageVar
  rw [zero_rpow hb.ne']; ring

lemma ageVar_nonneg (hp : 0 ≤ p) (hpq : p < q) (hb : 0 < b) : 0 ≤ ageVar p q b := by
  rcases hp.eq_or_lt with rfl | hp
  · rw [ageVar_start hb]; positivity
  · have hw : 0 < log q - log p := sub_pos.mpr (log_lt_log hp hpq)
    have := chiOf_nonneg (mul_pos hb hw)
    rw [ageVar_eq hp hpq hb]; positivity

end Stretch

/-! ## A row -/

/-- `f` at the end of a stretch, and 0 if it has none. -/
noncomputable def onEnd (f : ℝ → ℝ) : WithTop ℝ → ℝ
  | ⊤ => 0
  | (q : ℝ) => f q

/-- The age up to which the unit is known to have lived. -/
def Row.aliveAt (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => x
  | .running x => x
  | .failedBy _ => row.l
  | .failedBetween a _ => a

/-- The end of the range in which it is known to have failed; `⊤` if there is none, or if the age is known. -/
def Row.goneBy (row : Row) : WithTop ℝ :=
  match row.seen with
  | .failedAt _ => ⊤
  | .running _ => row.r
  | .failedBy x => x
  | .failedBetween _ b => b

/-- 1 for a failure at a known age, and 0 for any other row. -/
noncomputable def Row.exact (row : Row) : ℝ :=
  match row.seen with
  | .failedAt _ => 1
  | _ => 0

section RowParts

variable (row : Row) (c₁ b k : ℝ)

/-- What the row adds to the log-likelihood. -/
noncomputable def Row.valueAt : ℝ :=
  row.n * (row.exact * (log k + b * log row.aliveAt - log row.aliveAt) - k * hazSize row.l row.aliveAt b +
    onEnd (fun q => log (1 - exp (-(k * hazSize row.aliveAt q b)))) row.goneBy -
    onEnd (fun r => log (1 - exp (-(k * hazSize row.l r b)))) row.r)

/-- The slope of that in `b` where `log k` moves at the rate `c₁`: `D` of the page. -/
noncomputable def Row.alongLine : ℝ :=
  row.n * (row.exact * (c₁ + log row.aliveAt) - k * hazSize row.l row.aliveAt b * (c₁ + ageMean row.l row.aliveAt b) +
    onEnd (fun q => etaOf (k * hazSize row.aliveAt q b) * (c₁ + ageMean row.aliveAt q b)) row.goneBy -
    onEnd (fun r => etaOf (k * hazSize row.l r b) * (c₁ + ageMean row.l r b)) row.r)

/-- `η v + η (1 - z - η) s ^ 2` -/
noncomputable def bendPart (z s v : ℝ) : ℝ := etaOf z * v + etaOf z * (1 - z - etaOf z) * s ^ 2

/-- The slope of that: `D'` of the page. -/
noncomputable def Row.bendsAlong : ℝ :=
  row.n * (-(k * hazSize row.l row.aliveAt b * ((c₁ + ageMean row.l row.aliveAt b) ^ 2 + ageVar row.l row.aliveAt b)) +
    onEnd (fun q => bendPart (k * hazSize row.aliveAt q b) (c₁ + ageMean row.aliveAt q b) (ageVar row.aliveAt q b)) row.goneBy -
    onEnd (fun r => bendPart (k * hazSize row.l r b) (c₁ + ageMean row.l r b) (ageVar row.l r b)) row.r)

/-- The slope in `log k` at a held `b`: `S` of the page. -/
noncomputable def Row.inRate : ℝ :=
  row.n * (row.exact - k * hazSize row.l row.aliveAt b +
    onEnd (fun q => etaOf (k * hazSize row.aliveAt q b)) row.goneBy -
    onEnd (fun r => etaOf (k * hazSize row.l r b)) row.r)

/-- How that moves along the line: `S'` of the page. -/
noncomputable def Row.inRateMoves : ℝ :=
  row.n * (-(k * hazSize row.l row.aliveAt b * (c₁ + ageMean row.l row.aliveAt b)) +
    onEnd (fun q => etaOf (k * hazSize row.aliveAt q b) * (1 - k * hazSize row.aliveAt q b - etaOf (k * hazSize row.aliveAt q b)) *
      (c₁ + ageMean row.aliveAt q b)) row.goneBy -
    onEnd (fun r => etaOf (k * hazSize row.l r b) * (1 - k * hazSize row.l r b - etaOf (k * hazSize row.l r b)) *
      (c₁ + ageMean row.l r b)) row.r)

/-- Minus the second derivative in `x`, times `x ^ 2`, for the rate `x` times that of the line. -/
noncomputable def Row.bendsInRate : ℝ :=
  row.n * (row.exact + onEnd (fun q => 1 - chiOf (k * hazSize row.aliveAt q b)) row.goneBy -
    onEnd (fun r => 1 - chiOf (k * hazSize row.l r b)) row.r)

end RowParts

/-- What the parts of a legal row are. -/
lemma Row.parts {row : Row} (h : row.Legal) :
    0 < row.n ∧ 0 ≤ row.l ∧ row.l ≤ row.aliveAt ∧ (row.aliveAt : WithTop ℝ) < row.goneBy ∧ (row.l : WithTop ℝ) < row.r ∧
      (row.exact = 1 ∧ row.goneBy = ⊤ ∧ row.l < row.aliveAt ∨ row.exact = 0 ∧ row.goneBy ≤ row.r) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  refine ⟨hn, hl, ?_⟩
  cases seen with
  | failedAt x =>
    exact ⟨h.1.le, WithTop.coe_lt_top _, lt_of_lt_of_le (WithTop.coe_lt_coe.mpr h.1) h.2, Or.inl ⟨rfl, rfl, h.1⟩⟩
  | running x =>
    exact ⟨h.1, h.2, lt_of_le_of_lt (WithTop.coe_le_coe.mpr h.1) h.2, Or.inr ⟨rfl, le_rfl⟩⟩
  | failedBy x =>
    exact ⟨le_rfl, WithTop.coe_lt_coe.mpr h.1, lt_of_lt_of_le (WithTop.coe_lt_coe.mpr h.1) h.2, Or.inr ⟨rfl, h.2⟩⟩
  | failedBetween a b =>
    exact ⟨h.1, WithTop.coe_lt_coe.mpr h.2.1,
      lt_of_lt_of_le (WithTop.coe_lt_coe.mpr (lt_of_le_of_lt h.1 h.2.1)) h.2.2, Or.inr ⟨rfl, h.2.2⟩⟩

lemma logMass_onEnd {b k : ℝ} (p : ℝ) (q : WithTop ℝ) :
    logMass (gap b p q) (k / b) = onEnd (fun q => log (1 - exp (-(k * hazSize p q b)))) q := by
  induction q with
  | top => rfl
  | coe q =>
    show log (1 - exp (-((q ^ b - p ^ b) * (k / b)))) = log (1 - exp (-(k * ((q ^ b - p ^ b) / b))))
    rw [show (q ^ b - p ^ b) * (k / b) = k * ((q ^ b - p ^ b) / b) by ring]

/-- **`valueAt` is what the row adds**, at the shape `b` and the rate `k / b`. -/
lemma Row.valueAt_eq {row : Row} (h : row.Legal) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) :
    row.logLik (scaleAt b (k / b)) b = row.valueAt b k := by
  have hl' : 0 < k / b := div_pos hk hb
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  have ranges : ∀ (a : ℝ) (q : WithTop ℝ), l ≤ a → (a : WithTop ℝ) < q → (l : WithTop ℝ) < r →
      log (between (scaleAt b (k / b)) b a q) - log (between (scaleAt b (k / b)) b l r) =
        0 * (log k + b * log a - log a) - k * hazSize l a b +
          onEnd (fun q => log (1 - exp (-(k * hazSize a q b)))) q -
          onEnd (fun r => log (1 - exp (-(k * hazSize l r b)))) r := by
    intro a q ha haq hlr
    rw [log_between_scaleAt hb hl' (hl.trans ha) haq, log_between_scaleAt hb hl' hl hlr, logMass_onEnd,
      logMass_onEnd]
    unfold hazSize; ring
  unfold Row.logLik Row.valueAt
  congr 1
  cases seen with
  | failedAt x =>
    have hx : 0 < x := lt_of_le_of_lt hl h.1
    have hlr : (l : WithTop ℝ) < r := lt_of_lt_of_le (WithTop.coe_lt_coe.mpr h.1) h.2
    show log (dens (scaleAt b (k / b)) b x) - log (between (scaleAt b (k / b)) b l r) = _
    rw [log_dens_scaleAt hb hl' hx, log_between_scaleAt hb hl' hl hlr, logMass_onEnd]
    have e : log (k / b) + log (b * x ^ b / x) = log k + b * log x - log x := by
      have := (rpow_pos_of_pos hx b).ne'
      rw [log_div hk.ne' hb.ne', log_div (by positivity) hx.ne', log_mul hb.ne' this, log_rpow hx]; ring
    rw [e]
    simp only [Row.exact, Row.aliveAt, Row.goneBy, onEnd]
    unfold hazSize; ring
  | running x => exact ranges x r h.1 h.2 (lt_of_le_of_lt (WithTop.coe_le_coe.mpr h.1) h.2)
  | failedBy x =>
    exact ranges l x le_rfl (WithTop.coe_lt_coe.mpr h.1) (lt_of_lt_of_le (WithTop.coe_lt_coe.mpr h.1) h.2)
  | failedBetween a c =>
    exact ranges a c h.1 (WithTop.coe_lt_coe.mpr h.2.1)
      (lt_of_lt_of_le (WithTop.coe_lt_coe.mpr (lt_of_le_of_lt h.1 h.2.1)) h.2.2)

/-! ## Its slopes -/

/-- On the line the hazard of a stretch moves at the rate `z s`. -/
lemma hasDeriv_haz {k : ℝ → ℝ} {c₁ b p q : ℝ} (hk : HasDerivAt k (k b * c₁) b) (hp : 0 ≤ p) (hpq : p ≤ q)
    (hb : 0 < b) : HasDerivAt (fun b => k b * hazSize p q b) (k b * hazSize p q b * (c₁ + ageMean p q b)) b := by
  rcases hpq.eq_or_lt with rfl | hpq
  · have e : ∀ b, hazSize p p b = 0 := fun b => by simp [hazSize]
    simpa [e] using hasDerivAt_const b (0:ℝ)
  · exact (hk.mul (hasDeriv_hazSize hp hpq hb)).congr_deriv (by ring)

lemma hasDeriv_onEnd {F G : ℝ → ℝ → ℝ} {b : ℝ} {q : WithTop ℝ}
    (h : ∀ q' : ℝ, q = q' → HasDerivAt (fun b => F b q') (G b q') b) :
    HasDerivAt (fun b => onEnd (F b) q) (onEnd (G b) q) b := by
  induction q with
  | top => exact hasDerivAt_const b 0
  | coe q => exact h q rfl

section Slopes

variable {row : Row} {k : ℝ → ℝ} {c₁ b : ℝ}

/-- `z s` moves at the rate `z (s ^ 2 + v)`, also for the stretch that is empty. -/
lemma hasDeriv_zs {p q : ℝ} (hk : HasDerivAt k (k b * c₁) b) (hp : 0 ≤ p) (hpq : p ≤ q) (hb : 0 < b) :
    HasDerivAt (fun b => k b * hazSize p q b * (c₁ + ageMean p q b))
      (k b * hazSize p q b * ((c₁ + ageMean p q b) ^ 2 + ageVar p q b)) b := by
  rcases hpq.eq_or_lt with rfl | hpq
  · have e : ∀ b, hazSize p p b = 0 := fun b => by simp [hazSize]
    simpa [e] using hasDerivAt_const b (0:ℝ)
  · exact ((hasDeriv_haz hk hp hpq.le hb).mul ((hasDeriv_ageMean hp hpq hb).const_add c₁)).congr_deriv (by ring)

/-- `η(z)` along the line. -/
lemma hasDeriv_etaLine {p q : ℝ} (hk : HasDerivAt k (k b * c₁) b) (hkp : 0 < k b) (hp : 0 ≤ p) (hpq : p < q)
    (hb : 0 < b) : HasDerivAt (fun b => etaOf (k b * hazSize p q b))
      (etaOf (k b * hazSize p q b) * (1 - k b * hazSize p q b - etaOf (k b * hazSize p q b)) *
        (c₁ + ageMean p q b)) b := by
  have hz := mul_pos hkp (hazSize_pos hp hpq hb)
  refine (HasDerivAt.comp b (hasDeriv_etaOf hz) (hasDeriv_haz hk hp hpq.le hb)).congr_deriv ?_
  have := hz.ne'
  generalize k b * hazSize p q b = z at *
  field_simp

/-- **`alongLine` is the slope along the line.** -/
lemma Row.hasDeriv_valueAt (h : row.Legal) (hk : HasDerivAt k (k b * c₁) b) (hkp : 0 < k b) (hb : 0 < b) :
    HasDerivAt (fun b => row.valueAt b (k b)) (row.alongLine c₁ b (k b)) b := by
  obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts h
  have logs : ∀ p q : ℝ, 0 ≤ p → p < q → HasDerivAt (fun b => log (1 - exp (-(k b * hazSize p q b))))
      (etaOf (k b * hazSize p q b) * (c₁ + ageMean p q b)) b := by
    intro p q hp hpq
    have hz := mul_pos hkp (hazSize_pos hp hpq hb)
    refine (HasDerivAt.comp b (hasDeriv_logFail hz) (hasDeriv_haz hk hp hpq.le hb)).congr_deriv ?_
    have := hz.ne'
    generalize k b * hazSize p q b = z at *
    field_simp
  have h1 : HasDerivAt (fun b => row.exact * (log (k b) + b * log row.aliveAt - log row.aliveAt))
      (row.exact * (c₁ + log row.aliveAt)) b := by
    have h2 := (hk.log hkp.ne').add ((hasDerivAt_id b).mul_const (log row.aliveAt))
    refine ((h2.sub_const (log row.aliveAt)).const_mul row.exact).congr_deriv ?_
    have := hkp.ne'
    field_simp
  exact (((h1.sub (hasDeriv_haz hk hl hls hb)).add
    (hasDeriv_onEnd (F := fun b q => log (1 - exp (-(k b * hazSize row.aliveAt q b))))
      (G := fun b q => etaOf (k b * hazSize row.aliveAt q b) * (c₁ + ageMean row.aliveAt q b))
      fun q hq => logs _ _ (hl.trans hls) (WithTop.coe_lt_coe.mp (hq ▸ hstop)))).sub
    (hasDeriv_onEnd (F := fun b r => log (1 - exp (-(k b * hazSize row.l r b))))
      (G := fun b r => etaOf (k b * hazSize row.l r b) * (c₁ + ageMean row.l r b))
      fun q hq => logs _ _ hl (WithTop.coe_lt_coe.mp (hq ▸ hlr)))).const_mul row.n

/-- **`bendsAlong` is the slope of that.** -/
lemma Row.hasDeriv_alongLine (h : row.Legal) (hk : HasDerivAt k (k b * c₁) b) (hkp : 0 < k b) (hb : 0 < b) :
    HasDerivAt (fun b => row.alongLine c₁ b (k b)) (row.bendsAlong c₁ b (k b)) b := by
  obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts h
  have parts : ∀ p q : ℝ, 0 ≤ p → p < q → HasDerivAt
      (fun b => etaOf (k b * hazSize p q b) * (c₁ + ageMean p q b))
      (bendPart (k b * hazSize p q b) (c₁ + ageMean p q b) (ageVar p q b)) b := by
    intro p q hp hpq
    refine ((hasDeriv_etaLine hk hkp hp hpq hb).mul ((hasDeriv_ageMean hp hpq hb).const_add c₁)).congr_deriv ?_
    unfold bendPart; ring
  have h1 : HasDerivAt (fun _ : ℝ => row.exact * (c₁ + log row.aliveAt)) 0 b := hasDerivAt_const b _
  refine ((((h1.sub (hasDeriv_zs hk hl hls hb)).add
    (hasDeriv_onEnd (F := fun b q => etaOf (k b * hazSize row.aliveAt q b) * (c₁ + ageMean row.aliveAt q b))
      (G := fun b q => bendPart (k b * hazSize row.aliveAt q b) (c₁ + ageMean row.aliveAt q b) (ageVar row.aliveAt q b))
      fun q hq => parts _ _ (hl.trans hls) (WithTop.coe_lt_coe.mp (hq ▸ hstop)))).sub
    (hasDeriv_onEnd (F := fun b r => etaOf (k b * hazSize row.l r b) * (c₁ + ageMean row.l r b))
      (G := fun b r => bendPart (k b * hazSize row.l r b) (c₁ + ageMean row.l r b) (ageVar row.l r b))
      fun q hq => parts _ _ hl (WithTop.coe_lt_coe.mp (hq ▸ hlr)))).const_mul row.n).congr_deriv ?_
  unfold Row.bendsAlong; ring

/-- **`inRateMoves` is how `inRate` moves along the line.** -/
lemma Row.hasDeriv_inRate (h : row.Legal) (hk : HasDerivAt k (k b * c₁) b) (hkp : 0 < k b) (hb : 0 < b) :
    HasDerivAt (fun b => row.inRate b (k b)) (row.inRateMoves c₁ b (k b)) b := by
  obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts h
  have h1 : HasDerivAt (fun _ : ℝ => row.exact) 0 b := hasDerivAt_const b _
  refine ((((h1.sub (hasDeriv_haz hk hl hls hb)).add
    (hasDeriv_onEnd (F := fun b q => etaOf (k b * hazSize row.aliveAt q b))
      (G := fun b q => etaOf (k b * hazSize row.aliveAt q b) * (1 - k b * hazSize row.aliveAt q b -
        etaOf (k b * hazSize row.aliveAt q b)) * (c₁ + ageMean row.aliveAt q b))
      fun q hq => hasDeriv_etaLine hk hkp (hl.trans hls) (WithTop.coe_lt_coe.mp (hq ▸ hstop)) hb)).sub
    (hasDeriv_onEnd (F := fun b r => etaOf (k b * hazSize row.l r b))
      (G := fun b r => etaOf (k b * hazSize row.l r b) * (1 - k b * hazSize row.l r b -
        etaOf (k b * hazSize row.l r b)) * (c₁ + ageMean row.l r b))
      fun q hq => hasDeriv_etaLine hk hkp hl (WithTop.coe_lt_coe.mp (hq ▸ hlr)) hb)).const_mul row.n).congr_deriv ?_
  unfold Row.inRateMoves; ring

end Slopes

/-- `η (z + η) = 1 - χ` -/
lemma etaOf_chiOf {z : ℝ} (hz : 0 < z) : etaOf z * (z + etaOf z) = 1 - chiOf z := by
  have hs := (sinh_half_pos hz).ne'
  have h0 := (expm1_pos hz).ne'
  have e1 : exp z = exp (z / 2) * exp (z / 2) := by rw [← exp_add]; ring_nf
  have e2 : exp (z / 2) * exp (-(z / 2)) = 1 := by rw [← exp_add]; simp
  have e3 : exp z - 1 = 2 * sinh (z / 2) * exp (z / 2) := by
    rw [sinh_eq, e1]; linear_combination e2
  have h1 := (exp_pos (z / 2)).ne'
  unfold etaOf chiOf
  rw [e3]
  field_simp
  linear_combination z ^ 2 * (e1 - e3)

section InRate

variable {row : Row} {b k x : ℝ}

/-- In the rate itself, counted from that of the line, the slope is `inRate / x`. -/
lemma Row.hasDeriv_rate (h : row.Legal) (hb : 0 < b) (hk : 0 < k) (hx : 0 < x) :
    HasDerivAt (fun x => row.valueAt b (x * k)) (row.inRate b (x * k) / x) x ∧
      HasDerivAt (fun x => row.inRate b (x * k) / x) (-(row.bendsInRate b (x * k) / x ^ 2)) x := by
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  have dz : ∀ p q : ℝ, HasDerivAt (fun x => x * k * hazSize p q b) (k * hazSize p q b) x := fun p q => by
    simpa [mul_assoc] using (hasDerivAt_id x).mul_const (k * hazSize p q b)
  have pos : ∀ p q : ℝ, 0 ≤ p → p < q → 0 < x * k * hazSize p q b := fun p q hp hpq =>
    mul_pos (mul_pos hx hk) (hazSize_pos hp hpq hb)
  have logs : ∀ p q : ℝ, 0 ≤ p → p < q → HasDerivAt (fun x => log (1 - exp (-(x * k * hazSize p q b))))
      (etaOf (x * k * hazSize p q b) / x) x := by
    intro p q hp hpq
    refine (HasDerivAt.comp x (hasDeriv_logFail (pos p q hp hpq)) (dz p q)).congr_deriv ?_
    have h1 := hazSize_pos hp hpq hb
    field_simp
  have etas : ∀ p q : ℝ, 0 ≤ p → p < q → HasDerivAt (fun x => etaOf (x * k * hazSize p q b) / x)
      (-((1 - chiOf (x * k * hazSize p q b)) / x ^ 2)) x := by
    intro p q hp hpq
    have hz := pos p q hp hpq
    have h1 := (HasDerivAt.comp x (hasDeriv_etaOf hz) (dz p q)).div (hasDerivAt_id x) hx.ne'
    refine h1.congr_deriv ?_
    rw [← etaOf_chiOf hz]
    have h1 := hazSize_pos hp hpq hb
    simp only [id, Function.comp_apply]
    field_simp
    ring
  have ends : ∀ (F : ℝ → ℝ) (q : WithTop ℝ) (c : ℝ), onEnd (fun q => F q / c) q = onEnd F q / c := by
    intro F q c; induction q with
    | top => simp [onEnd]
    | coe q => rfl
  have ends' : ∀ (F : ℝ → ℝ) (q : WithTop ℝ), onEnd (fun q => -F q) q = -onEnd F q := by
    intro F q; induction q with
    | top => simp [onEnd]
    | coe q => rfl
  constructor
  · have h1 : HasDerivAt (fun x => row.exact * (log (x * k) + b * log row.aliveAt - log row.aliveAt))
        (row.exact / x) x := by
      have h2 := ((hasDerivAt_id x).mul_const k).log (mul_pos hx hk).ne'
      refine (((h2.add_const (b * log row.aliveAt)).sub_const (log row.aliveAt)).const_mul row.exact).congr_deriv ?_
      simp only [id]; field_simp
    have hd := ((((h1.sub (dz row.l row.aliveAt)).add
      (hasDeriv_onEnd (F := fun x q => log (1 - exp (-(x * k * hazSize row.aliveAt q b))))
        (G := fun x q => etaOf (x * k * hazSize row.aliveAt q b) / x)
        fun q hq => logs _ _ (hl.trans hls) (WithTop.coe_lt_coe.mp (hq ▸ hstop)))).sub
      (hasDeriv_onEnd (F := fun x r => log (1 - exp (-(x * k * hazSize row.l r b))))
        (G := fun x r => etaOf (x * k * hazSize row.l r b) / x)
        fun q hq => logs _ _ hl (WithTop.coe_lt_coe.mp (hq ▸ hlr)))).const_mul row.n)
    refine hd.congr_deriv ?_
    rw [ends, ends]; unfold Row.inRate; field_simp
  · have h1 : HasDerivAt (fun x => row.exact / x) (-(row.exact / x ^ 2)) x := by
      refine ((hasDerivAt_const x row.exact).div (hasDerivAt_id x) hx.ne').congr_deriv ?_
      simp only [id]; field_simp; ring
    have h2 : HasDerivAt (fun _ : ℝ => k * hazSize row.l row.aliveAt b) 0 x := hasDerivAt_const x _
    have hd := ((((h1.sub h2).add
      (hasDeriv_onEnd (F := fun x q => etaOf (x * k * hazSize row.aliveAt q b) / x)
        (G := fun x q => -((1 - chiOf (x * k * hazSize row.aliveAt q b)) / x ^ 2))
        fun q hq => etas _ _ (hl.trans hls) (WithTop.coe_lt_coe.mp (hq ▸ hstop)))).sub
      (hasDeriv_onEnd (F := fun x r => etaOf (x * k * hazSize row.l r b) / x)
        (G := fun x r => -((1 - chiOf (x * k * hazSize row.l r b)) / x ^ 2))
        fun q hq => etas _ _ hl (WithTop.coe_lt_coe.mp (hq ▸ hlr)))).const_mul row.n)
    refine (hd.congr_deriv ?_).congr_of_eventuallyEq ?_
    · rw [ends', ends', ends, ends]; unfold Row.bendsInRate; ring
    · filter_upwards [Ioi_mem_nhds hx] with y hy
      have hy : y ≠ 0 := ne_of_gt hy
      simp only [Pi.add_apply, Pi.sub_apply]
      rw [ends, ends]; unfold Row.inRate; field_simp

end InRate

/-! ## The sums over the rows -/

/-- The sum of a function of the rows. -/
noncomputable def sumRows (rows : List Row) (F : Row → ℝ) : ℝ := (rows.map F).sum

lemma hasDeriv_sumRows {rows : List Row} {F F' : Row → ℝ → ℝ} {b : ℝ}
    (h : ∀ row ∈ rows, HasDerivAt (F row) (F' row b) b) :
    HasDerivAt (fun b => sumRows rows fun row => F row b) (sumRows rows fun row => F' row b) b := by
  induction rows with
  | nil => simpa [sumRows] using hasDerivAt_const b (0:ℝ)
  | cons row rows ih =>
    simp only [sumRows, List.map_cons, List.sum_cons]
    exact (h row List.mem_cons_self).add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))

lemma sumRows_le {rows : List Row} {F G : Row → ℝ} (h : ∀ row ∈ rows, F row ≤ G row) :
    sumRows rows F ≤ sumRows rows G := List.sum_le_sum h

lemma sumRows_congr {rows : List Row} {F G : Row → ℝ} (h : ∀ row ∈ rows, F row = G row) :
    sumRows rows F = sumRows rows G := by unfold sumRows; rw [List.map_congr_left h]

lemma sumRows_neg (rows : List Row) (F : Row → ℝ) : (sumRows rows fun row => -F row) = -sumRows rows F := by
  induction rows with
  | nil => simp [sumRows]
  | cons r rs ih => simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢; rw [ih]; ring

lemma logLik_sumRows {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) :
    rateLik rows b (k / b) = sumRows rows fun row => row.valueAt b k :=
  sumRows_congr fun row hr => Row.valueAt_eq (h row hr) hb hk

/-- `log k` on the line: `c₀` in the middle `m`, with the slope `c₁`. -/
noncomputable def lineK (c₀ c₁ m b : ℝ) : ℝ := exp (c₀ + c₁ * (b - m))

lemma lineK_pos (c₀ c₁ m b : ℝ) : 0 < lineK c₀ c₁ m b := exp_pos _

lemma hasDeriv_lineK (c₀ c₁ m b : ℝ) : HasDerivAt (lineK c₀ c₁ m) (lineK c₀ c₁ m b * c₁) b := by
  have h := ((((hasDerivAt_id b).sub_const m).const_mul c₁).const_add c₀).exp
  exact h.congr_deriv (by simp only [id]; unfold lineK; ring)

/-- The most that `χ` of a range with an end can be over `x ^ 2`, for `x > 0` within `f` of 1, if its hazard is at most `z`. -/
noncomputable def mostChi (f z : ℝ) : ℝ :=
  if f < 1 then min (chiOf ((1 - f) * z) / (1 - f) ^ 2) (z ^ 2 / 12) else z ^ 2 / 12

/-- `μ` of Theorem 10b: `most` is for each row at least the hazard of its range, and `least` at most that of its window. -/
noncomputable def leastBend (rows : List Row) (f : ℝ) (most least : Row → ℝ) : ℝ :=
  sumRows rows fun row => row.n * (((row.exact + onEnd (fun _ => 1) row.goneBy - onEnd (fun _ => 1) row.r) +
    onEnd (fun _ => chiOf ((1 + f) * least row)) row.r) / (1 + f) ^ 2 - onEnd (fun _ => mostChi f (most row)) row.goneBy)

/-- A window with an end is that of an exact failure or of a range with an end. -/
lemma Row.alone_nonneg {row : Row} (h : row.Legal) :
    0 ≤ row.exact + onEnd (fun _ => 1) row.goneBy - onEnd (fun _ => 1) row.r := by
  obtain ⟨-, -, -, -, -, hkind⟩ := Row.parts h
  have one : ∀ q : WithTop ℝ, onEnd (fun _ => 1) q ≤ 1 ∧ 0 ≤ onEnd (fun _ => 1) q := by
    intro q; induction q with
    | top => simp [onEnd]
    | coe q => simp [onEnd]
  rcases hkind with ⟨h1, h2, -⟩ | ⟨h1, h2⟩
  · rw [h1, h2]; linarith [(one row.r).1, (one ⊤).2]
  · rw [h1]
    generalize row.goneBy = q at *
    generalize row.r = r at *
    induction r with
    | top => simpa [onEnd] using (one q).2
    | coe r =>
      induction q with
      | top => exact absurd h2 (not_le.mpr (WithTop.coe_lt_top r))
      | coe q => simp [onEnd]

lemma mostChi_ge {f z z' x : ℝ} (hx : 0 < x) (hf : |x - 1| ≤ f) (hz : 0 < z) (hzz : z ≤ z') :
    chiOf (x * z) / x ^ 2 ≤ mostChi f z' := by
  obtain ⟨h1, h2⟩ := abs_le.mp hf
  have hz' := hz.trans_le hzz
  have a1 : chiOf (x * z) / x ^ 2 ≤ z' ^ 2 / 12 := by
    have := chiOf_le (mul_pos hx hz)
    rw [div_le_iff₀ (by positivity)]
    have h3 : z ^ 2 ≤ z' ^ 2 := pow_le_pow_left₀ hz.le hzz 2
    have h4 := mul_le_mul_of_nonneg_left h3 (sq_nonneg x)
    nlinarith
  unfold mostChi
  split_ifs with hf1
  · refine le_min ?_ a1
    have hf0 : 0 < 1 - f := by linarith
    have h3 := chiSq_anti (v := (1 - f) * z') (w := x * z') (mul_pos hf0 hz')
      (mul_le_mul_of_nonneg_right (by linarith) hz'.le)
    have h4 := chiOf_mono (v := x * z) (w := x * z') (mul_pos hx hz) (mul_le_mul_of_nonneg_left hzz hx.le)
    have e1 : chiOf (x * z') / (x * z') ^ 2 = chiOf (x * z') / x ^ 2 / z' ^ 2 := by field_simp
    have e2 : chiOf ((1 - f) * z') / ((1 - f) * z') ^ 2 = chiOf ((1 - f) * z') / (1 - f) ^ 2 / z' ^ 2 := by
      field_simp
    rw [e1, e2, div_le_div_iff_of_pos_right (by positivity)] at h3
    exact (div_le_div_of_nonneg_right h4 (by positivity)).trans h3
  · exact a1

/-- **`leastBend` is a bound** of how the log-likelihood bends in the rate. -/
lemma leastBend_le {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {b k f x : ℝ} {most least : Row → ℝ} (hb : 0 < b)
    (hk : 0 < k) (hx : 0 < x) (hf : |x - 1| ≤ f)
    (hmost : ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → k * hazSize row.aliveAt q b ≤ most row)
    (hleast : ∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < least row ∧ least row ≤ k * hazSize row.l r b) :
    leastBend rows f most least ≤ sumRows rows fun row => row.bendsInRate b (x * k) / x ^ 2 := by
  refine sumRows_le fun row hr => ?_
  obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
  have alone := Row.alone_nonneg (h row hr)
  obtain ⟨h1, h2⟩ := abs_le.mp hf
  have hf0 : 0 ≤ f := (abs_nonneg _).trans hf
  have hxf : x ^ 2 ≤ (1 + f) ^ 2 := pow_le_pow_left₀ hx.le (by linarith) 2
  -- the window
  have w : 0 ≤ onEnd (fun _ => chiOf ((1 + f) * least row)) row.r ∧
      onEnd (fun _ => chiOf ((1 + f) * least row)) row.r / (1 + f) ^ 2 ≤
        onEnd (fun r => chiOf (x * k * hazSize row.l r b)) row.r / x ^ 2 := by
    have hle := hleast row hr
    generalize row.r = r at *
    induction r with
    | top => simp [onEnd]
    | coe r =>
      obtain ⟨g1, g2⟩ := hle r rfl
      have hf1 : 0 < 1 + f := by linarith
      refine ⟨chiOf_nonneg (mul_pos hf1 g1), ?_⟩
      show chiOf ((1 + f) * least row) / (1 + f) ^ 2 ≤ chiOf (x * k * hazSize row.l r b) / x ^ 2
      have g3 := chiSq_anti (v := x * least row) (w := (1 + f) * least row) (mul_pos hx g1)
        (mul_le_mul_of_nonneg_right (by linarith) g1.le)
      have e1 : chiOf (x * least row) / (x * least row) ^ 2 = chiOf (x * least row) / x ^ 2 / least row ^ 2 := by
        field_simp
      have e2 : chiOf ((1 + f) * least row) / ((1 + f) * least row) ^ 2 =
          chiOf ((1 + f) * least row) / (1 + f) ^ 2 / least row ^ 2 := by field_simp
      rw [e1, e2, div_le_div_iff_of_pos_right (by positivity)] at g3
      refine g3.trans (div_le_div_of_nonneg_right ?_ (by positivity))
      rw [mul_assoc]
      exact chiOf_mono (mul_pos hx g1) (mul_le_mul_of_nonneg_left g2 hx.le)
  -- the range
  have g : onEnd (fun q => chiOf (x * k * hazSize row.aliveAt q b)) row.goneBy / x ^ 2 ≤
      onEnd (fun _ => mostChi f (most row)) row.goneBy := by
    have hmo := hmost row hr
    generalize row.goneBy = q at *
    induction q with
    | top => simp [onEnd]
    | coe q =>
      show chiOf (x * k * hazSize row.aliveAt q b) / x ^ 2 ≤ mostChi f (most row)
      rw [mul_assoc]
      exact mostChi_ge hx hf (mul_pos hk (hazSize_pos (hl.trans hls) (WithTop.coe_lt_coe.mp hstop) hb)) (hmo q rfl)
  have split : ∀ (F : ℝ → ℝ) (q : WithTop ℝ), onEnd (fun q => 1 - F q) q = onEnd (fun _ => 1) q - onEnd F q := by
    intro F q; induction q with
    | top => simp [onEnd]
    | coe q => rfl
  unfold Row.bendsInRate
  rw [split, split, mul_div_assoc]
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  have a1 := div_le_div_of_nonneg_left alone (by positivity : 0 < x ^ 2) hxf
  rw [add_div]
  have e : (row.exact + (onEnd (fun _ => 1) row.goneBy - onEnd (fun q => chiOf (x * k * hazSize row.aliveAt q b)) row.goneBy) -
      (onEnd (fun _ => 1) row.r - onEnd (fun r => chiOf (x * k * hazSize row.l r b)) row.r)) / x ^ 2 =
      (row.exact + onEnd (fun _ => 1) row.goneBy - onEnd (fun _ => 1) row.r) / x ^ 2 +
        onEnd (fun r => chiOf (x * k * hazSize row.l r b)) row.r / x ^ 2 -
        onEnd (fun q => chiOf (x * k * hazSize row.aliveAt q b)) row.goneBy / x ^ 2 := by ring
  rw [e]
  linarith [w.2]

/-- `S` over the strip, from the middle: `S(m) + (b - m) S'` with `S'` somewhere on the strip. -/
theorem inRate_from_middle {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {lo hi m c₀ c₁ : ℝ} (hlo : 0 < lo)
    (hm : m ∈ Icc lo hi) {b : ℝ} (hb : b ∈ Icc lo hi) :
    ∃ x ∈ Icc lo hi, (sumRows rows fun row => row.inRate b (lineK c₀ c₁ m b)) =
      (sumRows rows fun row => row.inRate m (lineK c₀ c₁ m m)) +
        (b - m) * sumRows rows fun row => row.inRateMoves c₁ x (lineK c₀ c₁ m x) := by
  have d : ∀ b, 0 < b → HasDerivAt (fun b => sumRows rows fun row => row.inRate b (lineK c₀ c₁ m b))
      (sumRows rows fun row => row.inRateMoves c₁ b (lineK c₀ c₁ m b)) b := fun b hb =>
    hasDeriv_sumRows (F := fun row b => row.inRate b (lineK c₀ c₁ m b))
      (F' := fun row b => row.inRateMoves c₁ b (lineK c₀ c₁ m b)) fun row hr =>
      Row.hasDeriv_inRate (h row hr) (hasDeriv_lineK c₀ c₁ m b) (lineK_pos _ _ _ _) hb
  have dI : ∀ x ∈ Icc lo hi, 0 < x := fun x hx => hlo.trans_le hx.1
  rcases lt_trichotomy b m with hlt | rfl | hgt
  · have hsub : Icc b m ⊆ Icc lo hi := Icc_subset_Icc hb.1 hm.2
    obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope _ _ hlt
      (fun x hx => (d x (dI x (hsub hx))).continuousAt.continuousWithinAt)
      (fun x hx => d x (dI x (hsub (Ioo_subset_Icc_self hx))))
    refine ⟨x, hsub (Ioo_subset_Icc_self hx), ?_⟩
    rw [e]; have : m - b ≠ 0 := by linarith
    field_simp; ring
  · exact ⟨b, hb, by simp⟩
  · have hsub : Icc m b ⊆ Icc lo hi := Icc_subset_Icc hm.1 hb.2
    obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope _ _ hgt
      (fun x hx => (d x (dI x (hsub hx))).continuousAt.continuousWithinAt)
      (fun x hx => d x (dI x (hsub (Ioo_subset_Icc_self hx))))
    refine ⟨x, hsub (Ioo_subset_Icc_self hx), ?_⟩
    rw [e]; have : b - m ≠ 0 := by linarith
    field_simp; ring

/-- What bounds the gain of another rate: `U` and `D` bound the slope `S` in the rate and minus that slope at every shape of `I`. Either
`S` is nowhere above 0 and `G` is at least `D`, or for some `f` the log-likelihood bends by at least `μ` within `f` of the rate `k`, and
`max U D` is at most `f μ`; then `G` is at least `max U D ^ 2 / (2 μ)`. -/
def GainAtMost (rows : List Row) (I : Set ℝ) (k : ℝ → ℝ) (G : ℝ) : Prop :=
  ∃ U D : ℝ, (∀ b ∈ I, (sumRows rows fun row => row.inRate b (k b)) ∈ Icc (-D) U) ∧
    ((U ≤ 0 ∧ D ≤ G) ∨ ∃ (f μ : ℝ) (most least : Row → ℝ), 0 < μ ∧ max U D ≤ f * μ ∧ max U D ^ 2 / (2 * μ) ≤ G ∧
      μ ≤ leastBend rows f most least ∧
      (∀ b ∈ I, ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → k b * hazSize row.aliveAt q b ≤ most row) ∧
      ∀ b ∈ I, ∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < least row ∧ least row ≤ k b * hazSize row.l r b)

/-- **A ceiling from any rates.** At each shape of `I` some rate `k` is taken. If the log-likelihood there is at most `W`, and another rate
adds at most `G`, no Weibull with a shape in `I` is above `W + G`. With `I` the shapes from 0 to `v`, and `k` the same for all of them, or `k`
that number times the shape, it is Theorem 11 (a). -/
theorem ceiling_from_rates {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {I : Set ℝ} (hI : ∀ b ∈ I, 0 < b)
    {k : ℝ → ℝ} (hk : ∀ b ∈ I, 0 < k b) {W G : ℝ} (hW : ∀ b ∈ I, (sumRows rows fun row => row.valueAt b (k b)) ≤ W)
    (hG : GainAtMost rows I k G) : ∀ b ∈ I, ∀ alpha, 0 < alpha → logLik rows alpha b ≤ W + G := by
  obtain ⟨U, D, hS, hG⟩ := hG
  intro b hb alpha ha
  have hb0 := hI b hb
  have hk := hk b hb
  have hW := hW b hb
  set κ := k b with hκ
  -- in the rate, counted from that of the line
  set g : ℝ → ℝ := fun x => sumRows rows fun row => row.valueAt b (x * κ) with hg
  have eg : ∀ x, 0 < x → g x = rateLik rows b (x * κ / b) := fun x hx =>
    (logLik_sumRows h hb0 (mul_pos hx hk)).symm
  have hc : ConcaveOn ℝ (Ioi 0) g := by
    have h0 := sample_concave_rate h hb0
    refine ⟨convex_Ioi 0, fun x hx y hy s t hs ht hst => ?_⟩
    have hx : 0 < x := hx
    have hy : 0 < y := hy
    have hxy : 0 < s * x + t * y := by
      rcases hs.eq_or_lt with rfl | hs
      · rw [zero_add] at hst; rw [hst]; linarith
      · positivity
    have h1 := h0.2 (mem_Ioi.mpr (div_pos (mul_pos hx hk) hb0)) (mem_Ioi.mpr (div_pos (mul_pos hy hk) hb0)) hs ht hst
    simp only [smul_eq_mul] at h1 ⊢
    rw [eg x hx, eg y hy, eg _ hxy]
    rwa [show (s * x + t * y) * κ / b = s * (x * κ / b) + t * (y * κ / b) by ring]
  have d1 : ∀ x, 0 < x → HasDerivAt g (sumRows rows fun row => row.inRate b (x * κ) / x) x := fun x hx =>
    hasDeriv_sumRows (F := fun row x => row.valueAt b (x * κ)) (F' := fun row x => row.inRate b (x * κ) / x)
      fun row hr => (Row.hasDeriv_rate (h row hr) hb0 hk hx).1
  have d2 : ∀ x, 0 < x → HasDerivAt (fun x => sumRows rows fun row => row.inRate b (x * κ) / x)
      (sumRows rows fun row => -(row.bendsInRate b (x * κ) / x ^ 2)) x := fun x hx =>
    hasDeriv_sumRows (F := fun row x => row.inRate b (x * κ) / x)
      (F' := fun row x => -(row.bendsInRate b (x * κ) / x ^ 2))
      fun row hr => (Row.hasDeriv_rate (h row hr) hb0 hk hx).2
  have s1 : (sumRows rows fun row => row.inRate b (1 * κ) / 1) ∈ Icc (-D) U := by
    simpa only [one_mul, div_one] using hS b hb
  have gain : ∀ x, 0 < x → g x ≤ g 1 + G := by
    intro x hx
    rcases hG with ⟨hU, hD⟩ | ⟨f, μ, most, least, hμ, hsf, hval, hbend, hmost, hleast⟩
    · exact (gain_falling hc (d1 1 one_pos) (s1.2.trans hU) s1.1 hx).trans (by linarith)
    · refine (gain_any hμ hc d1 d2 (fun y hy hyf => ?_) (abs_le.mpr ⟨?_, ?_⟩) hsf hx).trans (by linarith)
      · rw [sumRows_neg]
        exact neg_le_neg (hbend.trans (leastBend_le h hb0 hk hy hyf (hmost b hb) (hleast b hb)))
      · linarith [s1.1, le_max_right U D]
      · linarith [s1.2, le_max_left U D]
  have hr : 0 < alpha ^ (-b) := rpow_pos_of_pos ha _
  have h3 := gain (alpha ^ (-b) * b / κ) (by positivity)
  rw [eg _ (by positivity), show alpha ^ (-b) * b / κ * κ / b = alpha ^ (-b) by field_simp, rateLik,
    scaleAt_rate ha hb0] at h3
  have h4 : g 1 = sumRows rows fun row => row.valueAt b κ := by simp only [hg, one_mul]
  rw [h4] at h3
  linarith

/-- **A ceiling over a strip of shapes**, Theorems 10a and 10b as SurPyval uses them, for rows of every kind in every
window. The strip goes from `lo` to `hi`, `m` is in it, and `log k` is on the line `c₀ + c₁ (b - m)`.

* `V` is at least the log-likelihood at `m` on the line.
* `R` is at least the rise along the line on either side of `m`: `Ap` and `Am` bound the slope at `m` and minus that slope, and
  `M` the second derivative all over the strip.
* `G` is at least what another rate adds (`GainAtMost`).

Then no Weibull with a shape in the strip has a log-likelihood above `V + R + G`, whatever its scale. -/
theorem ceiling_over_strip {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {lo hi m c₀ c₁ V R G Ap Am M : ℝ}
    (hlo : 0 < lo) (hm : m ∈ Icc lo hi)
    (hV : (sumRows rows fun row => row.valueAt m (exp c₀)) ≤ V)
    (hAp0 : 0 ≤ Ap) (hAm0 : 0 ≤ Am)
    (hAp : (sumRows rows fun row => row.alongLine c₁ m (exp c₀)) ≤ Ap)
    (hAm : -Am ≤ sumRows rows fun row => row.alongLine c₁ m (exp c₀))
    (hM : ∀ b ∈ Icc lo hi, (sumRows rows fun row => row.bendsAlong c₁ b (lineK c₀ c₁ m b)) ≤ M)
    (hRp : sideRise Ap M (hi - m) ≤ R) (hRm : sideRise Am M (m - lo) ≤ R)
    (hG : GainAtMost rows (Icc lo hi) (lineK c₀ c₁ m) G) :
    ∀ b ∈ Icc lo hi, ∀ alpha, 0 < alpha → logLik rows alpha b ≤ V + R + G := by
  have pos : ∀ b ∈ Icc lo hi, 0 < b := fun b hb => hlo.trans_le hb.1
  have em : lineK c₀ c₁ m m = exp c₀ := by simp [lineK]
  -- on the line
  have line : ∀ b ∈ Icc lo hi, (sumRows rows fun row => row.valueAt b (lineK c₀ c₁ m b)) ≤ V + R := by
    intro b hb
    have h1 := below_parabola (G := fun b => sumRows rows fun row => row.valueAt b (lineK c₀ c₁ m b))
      (G' := fun b => sumRows rows fun row => row.alongLine c₁ b (lineK c₀ c₁ m b))
      (G'' := fun b => sumRows rows fun row => row.bendsAlong c₁ b (lineK c₀ c₁ m b)) (convex_Icc lo hi) hm hb
      (fun x hx => hasDeriv_sumRows (F := fun row b => row.valueAt b (lineK c₀ c₁ m b))
        (F' := fun row b => row.alongLine c₁ b (lineK c₀ c₁ m b)) fun row hr =>
        Row.hasDeriv_valueAt (h row hr) (hasDeriv_lineK c₀ c₁ m x) (lineK_pos _ _ _ _) (pos x hx))
      (fun x hx => hasDeriv_sumRows (F := fun row b => row.alongLine c₁ b (lineK c₀ c₁ m b))
        (F' := fun row b => row.bendsAlong c₁ b (lineK c₀ c₁ m b)) fun row hr =>
        Row.hasDeriv_alongLine (h row hr) (hasDeriv_lineK c₀ c₁ m x) (lineK_pos _ _ _ _) (pos x hx)) hM
    simp only [em] at h1
    rcases le_total m b with hmb | hbm
    · have h2 := (side_ceiling (M := M) hAp0 hAp (sub_nonneg.mpr hmb) (sub_le_sub_right hb.2 m)).1
      linarith
    · have h2 := (side_ceiling (M := M) (s := -sumRows rows fun row => row.alongLine c₁ m (exp c₀)) hAm0 (by linarith)
        (sub_nonneg.mpr hbm) (sub_le_sub_left hb.1 m)).1
      have e : (m - b) ^ 2 = (b - m) ^ 2 := by ring
      rw [e] at h2
      linarith
  exact ceiling_from_rates h pos (fun b _ => lineK_pos c₀ c₁ m b) line hG

/-! ## Over a strip, from its ends or from its middle -/

/-- The mean of the log age rises with `b`. -/
lemma ageMean_mono {p q b c : ℝ} (hp : 0 ≤ p) (hpq : p < q) (hb : 0 < b) (hbc : b ≤ c) :
    ageMean p q b ≤ ageMean p q c := by
  have : MonotoneOn (ageMean p q) (Ioi 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ioi 0)
      (fun x hx => (hasDeriv_ageMean hp hpq hx).continuousAt.continuousWithinAt)
      (fun x hx => (hasDeriv_ageMean hp hpq (interior_subset hx)).differentiableAt.differentiableWithinAt) ?_
    intro x hx
    have hx : 0 < x := interior_subset hx
    rw [(hasDeriv_ageMean hp hpq hx).deriv]; exact ageVar_nonneg hp hpq hx
  exact this hb (hb.trans_le hbc) hbc

/-- The variance falls. -/
lemma ageVar_anti {p q b c : ℝ} (hp : 0 ≤ p) (hpq : p < q) (hb : 0 < b) (hbc : b ≤ c) :
    ageVar p q c ≤ ageVar p q b := by
  have hc := hb.trans_le hbc
  rcases hp.eq_or_lt with rfl | hp
  · rw [ageVar_start hb, ageVar_start hc]; gcongr
  · have hw : 0 < log q - log p := sub_pos.mpr (log_lt_log hp hpq)
    rw [ageVar_eq hp hpq hb, ageVar_eq hp hpq hc]
    exact mul_le_mul_of_nonneg_left
      (chiSq_anti (mul_pos hb hw) (mul_le_mul_of_nonneg_right hbc hw.le)) (sq_nonneg _)

/-- It is at most a twelfth of the length, on the log scale, squared. -/
lemma ageVar_le {p q b : ℝ} (hp : 0 < p) (hpq : p < q) (hb : 0 < b) :
    ageVar p q b ≤ (log q - log p) ^ 2 / 12 := by
  have hw : 0 < log q - log p := sub_pos.mpr (log_lt_log hp hpq)
  have h := chiOf_le (mul_pos hb hw)
  have h2 : chiOf (b * (log q - log p)) / (b * (log q - log p)) ^ 2 ≤ 1 / 12 := by
    rw [div_le_iff₀ (by positivity)]; linarith
  rw [ageVar_eq hp hpq hb]
  linarith [mul_le_mul_of_nonneg_left h2 (sq_nonneg (log q - log p))]

/-- The log of a hazard on the line, from the middle: its slope is `c₁` and the mean, somewhere on the strip. -/
theorem log_haz_from_middle {p q lo hi m c₀ c₁ : ℝ} (hp : 0 ≤ p) (hpq : p < q) (hlo : 0 < lo) (hm : m ∈ Icc lo hi)
    {b : ℝ} (hb : b ∈ Icc lo hi) : ∃ x ∈ Icc lo hi, log (lineK c₀ c₁ m b * hazSize p q b) =
      log (exp c₀ * hazSize p q m) + (b - m) * (c₁ + ageMean p q x) := by
  have dI : ∀ x ∈ Icc lo hi, 0 < x := fun x hx => hlo.trans_le hx.1
  have d : ∀ x, 0 < x → HasDerivAt (fun b => log (lineK c₀ c₁ m b * hazSize p q b)) (c₁ + ageMean p q x) x := by
    intro x hx
    have h1 := mul_pos (lineK_pos c₀ c₁ m x) (hazSize_pos hp hpq hx)
    refine ((hasDeriv_haz (hasDeriv_lineK c₀ c₁ m x) hp hpq.le hx).log h1.ne').congr_deriv ?_
    exact mul_div_cancel_left₀ _ h1.ne'
  have em : lineK c₀ c₁ m m = exp c₀ := by simp [lineK]
  rw [← em]
  rcases lt_trichotomy b m with hlt | rfl | hgt
  · have hsub : Icc b m ⊆ Icc lo hi := Icc_subset_Icc hb.1 hm.2
    obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope _ _ hlt
      (fun x hx => (d x (dI x (hsub hx))).continuousAt.continuousWithinAt)
      (fun x hx => d x (dI x (hsub (Ioo_subset_Icc_self hx))))
    refine ⟨x, hsub (Ioo_subset_Icc_self hx), ?_⟩
    rw [e]; have : m - b ≠ 0 := by linarith
    field_simp; ring
  · exact ⟨b, hb, by simp⟩
  · have hsub : Icc m b ⊆ Icc lo hi := Icc_subset_Icc hm.1 hb.2
    obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope _ _ hgt
      (fun x hx => (d x (dI x (hsub hx))).continuousAt.continuousWithinAt)
      (fun x hx => d x (dI x (hsub (Ioo_subset_Icc_self hx))))
    refine ⟨x, hsub (Ioo_subset_Icc_self hx), ?_⟩
    rw [e]; have : b - m ≠ 0 := by linarith
    field_simp; ring

/-- The log of a hazard in three parts, each of which rises or falls in `b`: the first is linear, and the last falls
(`shareOf_anti`). -/
lemma log_haz_parts {p q b k : ℝ} (hp : 0 < p) (hpq : p < q) (hb : 0 < b) (hk : 0 < k) :
    log (k * hazSize p q b) = (log k + b * log q) + log (log q - log p) +
      log ((1 - exp (-(b * (log q - log p)))) / (b * (log q - log p))) := by
  have hw : 0 < log q - log p := sub_pos.mpr (log_lt_log hp hpq)
  have hq : 0 < q ^ b := rpow_pos_of_pos (hp.trans hpq) b
  have h1 : 0 < 1 - exp (-(b * (log q - log p))) := by
    have : exp (-(b * (log q - log p))) < 1 := by rw [exp_lt_one_iff]; linarith [mul_pos hb hw]
    linarith
  have e : k * hazSize p q b =
      k * q ^ b * (log q - log p) * ((1 - exp (-(b * (log q - log p)))) / (b * (log q - log p))) := by
    have e1 : p ^ b = q ^ b * exp (-(b * (log q - log p))) := by
      rw [rpow_def_of_pos hp, rpow_def_of_pos (hp.trans hpq), ← exp_add]; ring_nf
    unfold hazSize
    rw [e1]; field_simp
  rw [e, log_mul (by positivity) (by positivity), log_mul (by positivity) hw.ne', log_mul hk.ne' hq.ne',
    log_rpow (hp.trans hpq)]

/-- From the start of time. -/
lemma log_haz_start {q b k : ℝ} (hq : 0 < q) (hb : 0 < b) (hk : 0 < k) :
    log (k * hazSize 0 q b) = (log k + b * log q) - log b := by
  have := rpow_pos_of_pos hq b
  unfold hazSize
  rw [zero_rpow hb.ne', sub_zero, log_mul hk.ne' (by positivity), log_div (by positivity) hb.ne', log_rpow hq]; ring

/-- `(1 - exp (-u)) / u` falls. -/
lemma shareOf_anti {u v : ℝ} (hu : 0 < u) (huv : u ≤ v) : (1 - exp (-v)) / v ≤ (1 - exp (-u)) / u := by
  have : AntitoneOn (fun u : ℝ => (1 - exp (-u)) / u) (Ioi 0) := by
    have d : ∀ u : ℝ, 0 < u → HasDerivAt (fun u : ℝ => (1 - exp (-u)) / u)
        ((exp (-u) * u - (1 - exp (-u))) / u ^ 2) u := by
      intro u hu
      have h1 : HasDerivAt (fun u => 1 - exp (-u)) (exp (-u)) u := by
        simpa using ((hasDerivAt_neg u).exp).const_sub 1
      exact (h1.div (hasDerivAt_id u) hu.ne').congr_deriv (by simp only [id, mul_one])
    refine antitoneOn_of_deriv_nonpos (convex_Ioi 0) (fun x hx => (d x hx).continuousAt.continuousWithinAt)
      (fun x hx => (d x (interior_subset hx)).differentiableAt.differentiableWithinAt) ?_
    intro x hx
    have hx : 0 < x := interior_subset hx
    rw [(d x hx).deriv]
    refine div_nonpos_of_nonpos_of_nonneg ?_ (sq_nonneg x)
    have h1 := add_one_le_exp x
    have h2 : exp (-x) * exp x = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos (-x)]
  exact this hu (hu.trans_le huv) huv

/-- In the chance of a range `E`, given a shut window `F`, the rate cancels but for two shares near 1: for small shapes the parts of Theorem 11 (a)
are bounded in this form. -/
lemma log_chance_ratio {k E F : ℝ} (hk : 0 < k) (hE : 0 < E) (hF : 0 < F) :
    log (1 - exp (-(k * E))) - log (1 - exp (-(k * F))) =
      log (E / F) + log ((1 - exp (-(k * E))) / (k * E)) - log ((1 - exp (-(k * F))) / (k * F)) := by
  have pos : ∀ z : ℝ, 0 < z → 0 < 1 - exp (-z) := fun z hz => by
    have : exp (-z) < 1 := by rw [exp_lt_one_iff]; linarith
    linarith
  rw [log_div (pos _ (mul_pos hk hE)).ne' (by positivity), log_div (pos _ (mul_pos hk hF)).ne' (by positivity),
    log_div hE.ne' hF.ne', log_mul hk.ne' hE.ne', log_mul hk.ne' hF.ne']
  ring

end Surpyval

#print axioms Surpyval.Row.valueAt_eq
#print axioms Surpyval.inRate_from_middle
#print axioms Surpyval.ceiling_from_rates
#print axioms Surpyval.ceiling_over_strip
#print axioms Surpyval.log_haz_from_middle
#print axioms Surpyval.ageVar_anti
#print axioms Surpyval.log_haz_parts
