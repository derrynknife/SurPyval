import SurpyvalProofs.CeilingNumbers
import SurpyvalProofs.CeilingEnds
import SurpyvalProofs.GompertzRows

/-!
# A ceiling over a strip of shapes for a Gompertz

Theorems 10a and 10b of `docs/proofs/counting_peaks.rst` for a Gompertz, with rows of every kind in every window (`gompertz_ceiling_over_strip`). The hazard is `rate * exp (shape * age)`, and the shape can be above 0, below 0 or 0: a strip may go
through 0, as every stretch has two ends (a unit is watched from the age 0 at the earliest). SurPyval takes the strips on either side of 0 apart.

`ageSize p q b` is the integral of `exp (b t)` over the ages from `p` to `q`, `ageTilt` the mean of the age there under these weights, and `ageSpread` the variance. The rest is as in `CeilingRows.lean`, with the age in the place of its log:
`gValue` is `ℓ`, `gAlong` is `D`, `gBends` is `D'`, `gRate` is `S`, `gRateMoves` is `S'`, and `gLeast` is `μ`. The last two sections bound their parts over a strip from its ends or its middle, and give the shapes far below 0 (`gompertz_ceiling_steep_down`, Theorem 12). For the shapes far above 0 a Gompertz is a Weibull on
`exp (age)`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval

/-! ## The likelihood of any rows -/

/-- The chance to fail after the age `p` and by `q`. Without an end it is that to live to `p`; for a shape below 0 some units never fail. -/
noncomputable def gompBetween (shape rate p : ℝ) : WithTop ℝ → ℝ
  | ⊤ => gompSurv shape rate p
  | (q : ℝ) => gompSurv shape rate p - gompSurv shape rate q

/-- The chance (or the density) of what is known. -/
noncomputable def Row.gompSeen (shape rate : ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => gompDens shape rate x
  | .running x => gompBetween shape rate x row.r
  | .failedBy x => gompBetween shape rate row.l x
  | .failedBetween a b => gompBetween shape rate a b

/-- The log-likelihood of a Gompertz for rows of every kind, each given its window. -/
noncomputable def gompLogLik (rows : List Row) (shape rate : ℝ) : ℝ :=
  (rows.map fun row => row.n * (log (row.gompSeen shape rate) - log (gompBetween shape rate row.l row.r))).sum

/-- For failures at known ages and units still running in windows without an end it is `gompLik` of `GompertzRows.lean`. -/
lemma gompLogLik_followed {rows : List Row} (h : ∀ row ∈ rows, row.r = ⊤ ∧ ((∃ x, row.seen = .failedAt x) ∨ ∃ x, row.seen = .running x)) (shape rate : ℝ) :
    gompLogLik rows shape rate = gompLik rows shape rate := by
  unfold gompLogLik gompLik
  refine congrArg List.sum (List.map_congr_left fun row hr => ?_)
  obtain ⟨h1, h2⟩ := h row hr
  obtain ⟨seen, l, r, n⟩ := row
  simp only at h1 h2
  subst h1
  rcases h2 with ⟨x, rfl⟩ | ⟨x, rfl⟩ <;> rfl

/-! ## A stretch of ages -/

/-- The integral of `exp (b t)` over the ages from `p` to `q`. -/
noncomputable def ageSize (p q b : ℝ) : ℝ := tiltInt (volume.restrict (Ioo p q)) (fun t => t) 0 b
/-- The mean age there, with the weights `exp (b t)`. -/
noncomputable def ageTilt (p q b : ℝ) : ℝ := tiltMean (volume.restrict (Ioo p q)) (fun t => t) b
/-- The variance there. -/
noncomputable def ageSpread (p q b : ℝ) : ℝ := tiltVar (volume.restrict (Ioo p q)) (fun t => t) b

section Stretch

variable {p q : ℝ}

lemma ageSize_is (p q b : ℝ) : ageSize p q b = ∫ t in Ioo p q, exp (b * t) := by unfold ageSize tiltInt; simp

lemma ageSize_self (p b : ℝ) : ageSize p p b = 0 := by rw [ageSize_is]; simp

lemma age_there (p q b : ℝ) : b ∈ interior (ProbabilityTheory.integrableExpSet (fun t : ℝ => t) (volume.restrict (Ioo p q))) := by
  have e : ProbabilityTheory.integrableExpSet (fun t : ℝ => t) (volume.restrict (Ioo p q)) = univ := by
    refine eq_univ_of_forall fun b => ?_
    have c : IntegrableOn (fun t : ℝ => exp (b * t)) (Icc p q) := (by fun_prop : Continuous _).continuousOn.integrableOn_Icc
    exact c.mono_set Ioo_subset_Icc_self
  rw [e, interior_univ]; exact mem_univ _

lemma ageSize_pos (hpq : p < q) (b : ℝ) : 0 < ageSize p q b := by
  refine tiltInt_pos (age_there p q b) ?_
  rw [Ne, Measure.restrict_eq_zero, Real.volume_Ioo]
  simp [hpq]

lemma hasDeriv_ageSize (hpq : p < q) (b : ℝ) : HasDerivAt (ageSize p q) (ageSize p q b * ageTilt p q b) b := by
  refine (hasDeriv_tiltInt (age_there p q b) 0).congr_deriv ?_
  have := (ageSize_pos hpq b).ne'
  unfold ageTilt tiltMean ageSize at *
  field_simp

lemma hasDeriv_ageTilt (hpq : p < q) (b : ℝ) : HasDerivAt (ageTilt p q) (ageSpread p q b) b :=
  hasDeriv_tiltMean (age_there p q b) (ageSize_pos hpq b)

lemma ageSize_mono {l r : ℝ} (hl : l ≤ p) (hr : q ≤ r) (b : ℝ) : ageSize p q b ≤ ageSize l r b := by
  rw [ageSize_is, ageSize_is]
  have c : IntegrableOn (fun t : ℝ => exp (b * t)) (Icc l r) := (by fun_prop : Continuous _).continuousOn.integrableOn_Icc
  exact setIntegral_mono_set (c.mono_set Ioo_subset_Icc_self) (Eventually.of_forall fun t => (exp_pos _).le) (Eventually.of_forall fun x hx => Ioo_subset_Ioo hl hr hx)

end Stretch

/-! ## A row -/

section RowParts

variable (row : Row) (c₁ b k : ℝ)

/-- What the row adds to the log-likelihood. -/
noncomputable def Row.gValue : ℝ :=
  row.n * (row.exact * (log k + b * row.aliveAt) - k * ageSize row.l row.aliveAt b +
    onEnd (fun q => log (1 - exp (-(k * ageSize row.aliveAt q b)))) row.goneBy -
    onEnd (fun r => log (1 - exp (-(k * ageSize row.l r b)))) row.r)

/-- The slope of that in `b` where `log k` moves at the rate `c₁`: `D` of the page. -/
noncomputable def Row.gAlong : ℝ :=
  row.n * (row.exact * (c₁ + row.aliveAt) - k * ageSize row.l row.aliveAt b * (c₁ + ageTilt row.l row.aliveAt b) +
    onEnd (fun q => etaOf (k * ageSize row.aliveAt q b) * (c₁ + ageTilt row.aliveAt q b)) row.goneBy -
    onEnd (fun r => etaOf (k * ageSize row.l r b) * (c₁ + ageTilt row.l r b)) row.r)

/-- The slope of that: `D'` of the page. -/
noncomputable def Row.gBends : ℝ :=
  row.n * (-(k * ageSize row.l row.aliveAt b * ((c₁ + ageTilt row.l row.aliveAt b) ^ 2 + ageSpread row.l row.aliveAt b)) +
    onEnd (fun q => bendPart (k * ageSize row.aliveAt q b) (c₁ + ageTilt row.aliveAt q b) (ageSpread row.aliveAt q b)) row.goneBy -
    onEnd (fun r => bendPart (k * ageSize row.l r b) (c₁ + ageTilt row.l r b) (ageSpread row.l r b)) row.r)

/-- The slope in `log k` at a held `b`: `S` of the page. -/
noncomputable def Row.gRate : ℝ :=
  row.n * (row.exact - k * ageSize row.l row.aliveAt b +
    onEnd (fun q => etaOf (k * ageSize row.aliveAt q b)) row.goneBy -
    onEnd (fun r => etaOf (k * ageSize row.l r b)) row.r)

/-- How that moves along the line: `S'` of the page. -/
noncomputable def Row.gRateMoves : ℝ :=
  row.n * (-(k * ageSize row.l row.aliveAt b * (c₁ + ageTilt row.l row.aliveAt b)) +
    onEnd (fun q => etaOf (k * ageSize row.aliveAt q b) * (1 - k * ageSize row.aliveAt q b - etaOf (k * ageSize row.aliveAt q b)) *
      (c₁ + ageTilt row.aliveAt q b)) row.goneBy -
    onEnd (fun r => etaOf (k * ageSize row.l r b) * (1 - k * ageSize row.l r b - etaOf (k * ageSize row.l r b)) *
      (c₁ + ageTilt row.l r b)) row.r)

/-- Minus the second derivative in `x`, times `x ^ 2`, for the rate `x` times that of the line. -/
noncomputable def Row.gBendsInRate : ℝ :=
  row.n * (row.exact + onEnd (fun q => 1 - chiOf (k * ageSize row.aliveAt q b)) row.goneBy -
    onEnd (fun r => 1 - chiOf (k * ageSize row.l r b)) row.r)

end RowParts

section Slopes

variable {row : Row} {k : ℝ → ℝ} {c₁ b : ℝ}

/-- The hazard over a stretch, along the line. -/
lemma hasDeriv_gHaz {p q : ℝ} (hk : HasDerivAt k (k b * c₁) b) (hpq : p ≤ q) :
    HasDerivAt (fun b => k b * ageSize p q b) (k b * ageSize p q b * (c₁ + ageTilt p q b)) b := by
  rcases hpq.eq_or_lt with rfl | hpq
  · simpa [ageSize_self] using hasDerivAt_const b (0:ℝ)
  · exact (hk.mul (hasDeriv_ageSize hpq b)).congr_deriv (by ring)

/-- `z s` moves at the rate `z (s ^ 2 + v)`, also for the stretch that is empty. -/
lemma hasDeriv_gZs {p q : ℝ} (hk : HasDerivAt k (k b * c₁) b) (hpq : p ≤ q) :
    HasDerivAt (fun b => k b * ageSize p q b * (c₁ + ageTilt p q b))
      (k b * ageSize p q b * ((c₁ + ageTilt p q b) ^ 2 + ageSpread p q b)) b := by
  rcases hpq.eq_or_lt with rfl | hpq
  · simpa [ageSize_self] using hasDerivAt_const b (0:ℝ)
  · exact ((hasDeriv_gHaz hk hpq.le).mul ((hasDeriv_ageTilt hpq b).const_add c₁)).congr_deriv (by ring)

/-- `η(z)` along the line. -/
lemma hasDeriv_gEta {p q : ℝ} (hk : HasDerivAt k (k b * c₁) b) (hkp : 0 < k b) (hpq : p < q) : HasDerivAt (fun b => etaOf (k b * ageSize p q b))
      (etaOf (k b * ageSize p q b) * (1 - k b * ageSize p q b - etaOf (k b * ageSize p q b)) *
        (c₁ + ageTilt p q b)) b := by
  have hz := mul_pos hkp (ageSize_pos hpq b)
  refine (HasDerivAt.comp b (hasDeriv_etaOf hz) (hasDeriv_gHaz hk hpq.le)).congr_deriv ?_
  have := hz.ne'
  generalize k b * ageSize p q b = z at *
  field_simp

/-- **`gAlong` is the slope along the line.** -/
lemma Row.hasDeriv_gValue (h : row.Legal) (hk : HasDerivAt k (k b * c₁) b) (hkp : 0 < k b) :
    HasDerivAt (fun b => row.gValue b (k b)) (row.gAlong c₁ b (k b)) b := by
  obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts h
  have logs : ∀ p q : ℝ, p < q → HasDerivAt (fun b => log (1 - exp (-(k b * ageSize p q b))))
      (etaOf (k b * ageSize p q b) * (c₁ + ageTilt p q b)) b := by
    intro p q hpq
    have hz := mul_pos hkp (ageSize_pos hpq b)
    refine (HasDerivAt.comp b (hasDeriv_logFail hz) (hasDeriv_gHaz hk hpq.le)).congr_deriv ?_
    have := hz.ne'
    generalize k b * ageSize p q b = z at *
    field_simp
  have h1 : HasDerivAt (fun b => row.exact * (log (k b) + b * row.aliveAt))
      (row.exact * (c₁ + row.aliveAt)) b := by
    have h2 := (hk.log hkp.ne').add ((hasDerivAt_id b).mul_const (row.aliveAt))
    refine (h2.const_mul row.exact).congr_deriv ?_
    have := hkp.ne'
    field_simp
  exact (((h1.sub (hasDeriv_gHaz hk hls)).add
    (hasDeriv_onEnd (F := fun b q => log (1 - exp (-(k b * ageSize row.aliveAt q b))))
      (G := fun b q => etaOf (k b * ageSize row.aliveAt q b) * (c₁ + ageTilt row.aliveAt q b))
      fun q hq => logs _ _ (WithTop.coe_lt_coe.mp (hq ▸ hstop)))).sub
    (hasDeriv_onEnd (F := fun b r => log (1 - exp (-(k b * ageSize row.l r b))))
      (G := fun b r => etaOf (k b * ageSize row.l r b) * (c₁ + ageTilt row.l r b))
      fun q hq => logs _ _ (WithTop.coe_lt_coe.mp (hq ▸ hlr)))).const_mul row.n

/-- **`gBends` is the slope of that.** -/
lemma Row.hasDeriv_gAlong (h : row.Legal) (hk : HasDerivAt k (k b * c₁) b) (hkp : 0 < k b) :
    HasDerivAt (fun b => row.gAlong c₁ b (k b)) (row.gBends c₁ b (k b)) b := by
  obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts h
  have parts : ∀ p q : ℝ, p < q → HasDerivAt
      (fun b => etaOf (k b * ageSize p q b) * (c₁ + ageTilt p q b))
      (bendPart (k b * ageSize p q b) (c₁ + ageTilt p q b) (ageSpread p q b)) b := by
    intro p q hpq
    refine ((hasDeriv_gEta hk hkp hpq).mul ((hasDeriv_ageTilt hpq b).const_add c₁)).congr_deriv ?_
    unfold bendPart; ring
  have h1 : HasDerivAt (fun _ : ℝ => row.exact * (c₁ + row.aliveAt)) 0 b := hasDerivAt_const b _
  refine ((((h1.sub (hasDeriv_gZs hk hls)).add
    (hasDeriv_onEnd (F := fun b q => etaOf (k b * ageSize row.aliveAt q b) * (c₁ + ageTilt row.aliveAt q b))
      (G := fun b q => bendPart (k b * ageSize row.aliveAt q b) (c₁ + ageTilt row.aliveAt q b) (ageSpread row.aliveAt q b))
      fun q hq => parts _ _ (WithTop.coe_lt_coe.mp (hq ▸ hstop)))).sub
    (hasDeriv_onEnd (F := fun b r => etaOf (k b * ageSize row.l r b) * (c₁ + ageTilt row.l r b))
      (G := fun b r => bendPart (k b * ageSize row.l r b) (c₁ + ageTilt row.l r b) (ageSpread row.l r b))
      fun q hq => parts _ _ (WithTop.coe_lt_coe.mp (hq ▸ hlr)))).const_mul row.n).congr_deriv ?_
  unfold Row.gBends; ring

/-- **`gRateMoves` is how `gRate` moves along the line.** -/
lemma Row.hasDeriv_gRate (h : row.Legal) (hk : HasDerivAt k (k b * c₁) b) (hkp : 0 < k b) :
    HasDerivAt (fun b => row.gRate b (k b)) (row.gRateMoves c₁ b (k b)) b := by
  obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts h
  have h1 : HasDerivAt (fun _ : ℝ => row.exact) 0 b := hasDerivAt_const b _
  refine ((((h1.sub (hasDeriv_gHaz hk hls)).add
    (hasDeriv_onEnd (F := fun b q => etaOf (k b * ageSize row.aliveAt q b))
      (G := fun b q => etaOf (k b * ageSize row.aliveAt q b) * (1 - k b * ageSize row.aliveAt q b -
        etaOf (k b * ageSize row.aliveAt q b)) * (c₁ + ageTilt row.aliveAt q b))
      fun q hq => hasDeriv_gEta hk hkp (WithTop.coe_lt_coe.mp (hq ▸ hstop)))).sub
    (hasDeriv_onEnd (F := fun b r => etaOf (k b * ageSize row.l r b))
      (G := fun b r => etaOf (k b * ageSize row.l r b) * (1 - k b * ageSize row.l r b -
        etaOf (k b * ageSize row.l r b)) * (c₁ + ageTilt row.l r b))
      fun q hq => hasDeriv_gEta hk hkp (WithTop.coe_lt_coe.mp (hq ▸ hlr)))).const_mul row.n).congr_deriv ?_
  unfold Row.gRateMoves; ring

end Slopes

section InRate

variable {row : Row} {b k x : ℝ}

/-- In the rate itself, counted from that of the line, the slope is `gRate / x`. -/
lemma Row.hasDeriv_gRateIn (h : row.Legal) (hk : 0 < k) (hx : 0 < x) :
    HasDerivAt (fun x => row.gValue b (x * k)) (row.gRate b (x * k) / x) x ∧
      HasDerivAt (fun x => row.gRate b (x * k) / x) (-(row.gBendsInRate b (x * k) / x ^ 2)) x := by
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  have dz : ∀ p q : ℝ, HasDerivAt (fun x => x * k * ageSize p q b) (k * ageSize p q b) x := fun p q => by
    simpa [mul_assoc] using (hasDerivAt_id x).mul_const (k * ageSize p q b)
  have pos : ∀ p q : ℝ, p < q → 0 < x * k * ageSize p q b := fun p q hpq =>
    mul_pos (mul_pos hx hk) (ageSize_pos hpq b)
  have logs : ∀ p q : ℝ, p < q → HasDerivAt (fun x => log (1 - exp (-(x * k * ageSize p q b))))
      (etaOf (x * k * ageSize p q b) / x) x := by
    intro p q hpq
    refine (HasDerivAt.comp x (hasDeriv_logFail (pos p q hpq)) (dz p q)).congr_deriv ?_
    have h1 := ageSize_pos hpq b
    field_simp
  have etas : ∀ p q : ℝ, p < q → HasDerivAt (fun x => etaOf (x * k * ageSize p q b) / x)
      (-((1 - chiOf (x * k * ageSize p q b)) / x ^ 2)) x := by
    intro p q hpq
    have hz := pos p q hpq
    have h1 := (HasDerivAt.comp x (hasDeriv_etaOf hz) (dz p q)).div (hasDerivAt_id x) hx.ne'
    refine h1.congr_deriv ?_
    rw [← etaOf_chiOf hz]
    have h1 := ageSize_pos hpq b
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
  · have h1 : HasDerivAt (fun x => row.exact * (log (x * k) + b * row.aliveAt))
        (row.exact / x) x := by
      have h2 := ((hasDerivAt_id x).mul_const k).log (mul_pos hx hk).ne'
      refine ((h2.add_const (b * row.aliveAt)).const_mul row.exact).congr_deriv ?_
      simp only [id]; field_simp
    have hd := ((((h1.sub (dz row.l row.aliveAt)).add
      (hasDeriv_onEnd (F := fun x q => log (1 - exp (-(x * k * ageSize row.aliveAt q b))))
        (G := fun x q => etaOf (x * k * ageSize row.aliveAt q b) / x)
        fun q hq => logs _ _ (WithTop.coe_lt_coe.mp (hq ▸ hstop)))).sub
      (hasDeriv_onEnd (F := fun x r => log (1 - exp (-(x * k * ageSize row.l r b))))
        (G := fun x r => etaOf (x * k * ageSize row.l r b) / x)
        fun q hq => logs _ _ (WithTop.coe_lt_coe.mp (hq ▸ hlr)))).const_mul row.n)
    refine hd.congr_deriv ?_
    rw [ends, ends]; unfold Row.gRate; field_simp
  · have h1 : HasDerivAt (fun x => row.exact / x) (-(row.exact / x ^ 2)) x := by
      refine ((hasDerivAt_const x row.exact).div (hasDerivAt_id x) hx.ne').congr_deriv ?_
      simp only [id]; field_simp; ring
    have h2 : HasDerivAt (fun _ : ℝ => k * ageSize row.l row.aliveAt b) 0 x := hasDerivAt_const x _
    have hd := ((((h1.sub h2).add
      (hasDeriv_onEnd (F := fun x q => etaOf (x * k * ageSize row.aliveAt q b) / x)
        (G := fun x q => -((1 - chiOf (x * k * ageSize row.aliveAt q b)) / x ^ 2))
        fun q hq => etas _ _ (WithTop.coe_lt_coe.mp (hq ▸ hstop)))).sub
      (hasDeriv_onEnd (F := fun x r => etaOf (x * k * ageSize row.l r b) / x)
        (G := fun x r => -((1 - chiOf (x * k * ageSize row.l r b)) / x ^ 2))
        fun q hq => etas _ _ (WithTop.coe_lt_coe.mp (hq ▸ hlr)))).const_mul row.n)
    refine (hd.congr_deriv ?_).congr_of_eventuallyEq ?_
    · rw [ends', ends', ends, ends]; unfold Row.gBendsInRate; ring
    · filter_upwards [Ioi_mem_nhds hx] with y hy
      have hy : y ≠ 0 := ne_of_gt hy
      simp only [Pi.add_apply, Pi.sub_apply]
      rw [ends, ends]; unfold Row.gRate; field_simp

end InRate

/-- `μ` of Theorem 10b: `most` is for each row at least the hazard of its range, and `least` at most that of its window. -/
noncomputable def gLeast (rows : List Row) (f : ℝ) (most least : Row → ℝ) : ℝ :=
  sumRows rows fun row => row.n * (((row.exact + onEnd (fun _ => 1) row.goneBy - onEnd (fun _ => 1) row.r) +
    onEnd (fun _ => chiOf ((1 + f) * least row)) row.r) / (1 + f) ^ 2 - onEnd (fun _ => mostChi f (most row)) row.goneBy)

/-- **`gLeast` is a bound** of how the log-likelihood bends in the rate. -/
lemma gLeast_le {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {b k f x : ℝ} {most least : Row → ℝ}
    (hk : 0 < k) (hx : 0 < x) (hf : |x - 1| ≤ f)
    (hmost : ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → k * ageSize row.aliveAt q b ≤ most row)
    (hleast : ∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < least row ∧ least row ≤ k * ageSize row.l r b) :
    gLeast rows f most least ≤ sumRows rows fun row => row.gBendsInRate b (x * k) / x ^ 2 := by
  refine sumRows_le fun row hr => ?_
  obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
  have alone := Row.alone_nonneg (h row hr)
  obtain ⟨h1, h2⟩ := abs_le.mp hf
  have hf0 : 0 ≤ f := (abs_nonneg _).trans hf
  have hxf : x ^ 2 ≤ (1 + f) ^ 2 := pow_le_pow_left₀ hx.le (by linarith) 2
  -- the window
  have w : 0 ≤ onEnd (fun _ => chiOf ((1 + f) * least row)) row.r ∧
      onEnd (fun _ => chiOf ((1 + f) * least row)) row.r / (1 + f) ^ 2 ≤
        onEnd (fun r => chiOf (x * k * ageSize row.l r b)) row.r / x ^ 2 := by
    have hle := hleast row hr
    generalize row.r = r at *
    induction r with
    | top => simp [onEnd]
    | coe r =>
      obtain ⟨g1, g2⟩ := hle r rfl
      have hf1 : 0 < 1 + f := by linarith
      refine ⟨chiOf_nonneg (mul_pos hf1 g1), ?_⟩
      show chiOf ((1 + f) * least row) / (1 + f) ^ 2 ≤ chiOf (x * k * ageSize row.l r b) / x ^ 2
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
  have g : onEnd (fun q => chiOf (x * k * ageSize row.aliveAt q b)) row.goneBy / x ^ 2 ≤
      onEnd (fun _ => mostChi f (most row)) row.goneBy := by
    have hmo := hmost row hr
    generalize row.goneBy = q at *
    induction q with
    | top => simp [onEnd]
    | coe q =>
      show chiOf (x * k * ageSize row.aliveAt q b) / x ^ 2 ≤ mostChi f (most row)
      rw [mul_assoc]
      exact mostChi_ge hx hf (mul_pos hk (ageSize_pos (WithTop.coe_lt_coe.mp hstop) b)) (hmo q rfl)
  have split : ∀ (F : ℝ → ℝ) (q : WithTop ℝ), onEnd (fun q => 1 - F q) q = onEnd (fun _ => 1) q - onEnd F q := by
    intro F q; induction q with
    | top => simp [onEnd]
    | coe q => rfl
  unfold Row.gBendsInRate
  rw [split, split, mul_div_assoc]
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  have a1 := div_le_div_of_nonneg_left alone (by positivity : 0 < x ^ 2) hxf
  rw [add_div]
  have e : (row.exact + (onEnd (fun _ => 1) row.goneBy - onEnd (fun q => chiOf (x * k * ageSize row.aliveAt q b)) row.goneBy) -
      (onEnd (fun _ => 1) row.r - onEnd (fun r => chiOf (x * k * ageSize row.l r b)) row.r)) / x ^ 2 =
      (row.exact + onEnd (fun _ => 1) row.goneBy - onEnd (fun _ => 1) row.r) / x ^ 2 +
        onEnd (fun r => chiOf (x * k * ageSize row.l r b)) row.r / x ^ 2 -
        onEnd (fun q => chiOf (x * k * ageSize row.aliveAt q b)) row.goneBy / x ^ 2 := by ring
  rw [e]
  linarith [w.2]

/-- `S` over the strip, from the middle: `S(m) + (b - m) S'` with `S'` somewhere on the strip. -/
theorem gRate_from_middle {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {lo hi m c₀ c₁ : ℝ} (hm : m ∈ Icc lo hi)
    {b : ℝ} (hb : b ∈ Icc lo hi) :
    ∃ x ∈ Icc lo hi, (sumRows rows fun row => row.gRate b (lineK c₀ c₁ m b)) =
      (sumRows rows fun row => row.gRate m (lineK c₀ c₁ m m)) +
        (b - m) * sumRows rows fun row => row.gRateMoves c₁ x (lineK c₀ c₁ m x) := by
  have d : ∀ b, HasDerivAt (fun b => sumRows rows fun row => row.gRate b (lineK c₀ c₁ m b))
      (sumRows rows fun row => row.gRateMoves c₁ b (lineK c₀ c₁ m b)) b := fun b =>
    hasDeriv_sumRows (F := fun row b => row.gRate b (lineK c₀ c₁ m b))
      (F' := fun row b => row.gRateMoves c₁ b (lineK c₀ c₁ m b)) fun row hr =>
      Row.hasDeriv_gRate (h row hr) (hasDeriv_lineK c₀ c₁ m b) (lineK_pos _ _ _ _)
  rcases lt_trichotomy b m with hlt | rfl | hgt
  · have hsub : Icc b m ⊆ Icc lo hi := Icc_subset_Icc hb.1 hm.2
    obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope _ _ hlt
      (fun x _ => (d x).continuousAt.continuousWithinAt)
      (fun x _ => d x)
    refine ⟨x, hsub (Ioo_subset_Icc_self hx), ?_⟩
    rw [e]; have : m - b ≠ 0 := by linarith
    field_simp; ring
  · exact ⟨b, hb, by simp⟩
  · have hsub : Icc m b ⊆ Icc lo hi := Icc_subset_Icc hm.1 hb.2
    obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope _ _ hgt
      (fun x _ => (d x).continuousAt.continuousWithinAt)
      (fun x _ => d x)
    refine ⟨x, hsub (Ioo_subset_Icc_self hx), ?_⟩
    rw [e]; have : b - m ≠ 0 := by linarith
    field_simp; ring

/-- What bounds the gain of another rate: `U` and `D` bound the slope `S` in the rate and minus that slope at every shape of `I`. Either
`S` is nowhere above 0 and `G` is at least `D`, or for some `f` the log-likelihood bends by at least `μ` within `f` of the rate `k`, and
`max U D` is at most `f μ`; then `G` is at least `max U D ^ 2 / (2 μ)`. -/
def GGainAtMost (rows : List Row) (I : Set ℝ) (k : ℝ → ℝ) (G : ℝ) : Prop :=
  ∃ U D : ℝ, (∀ b ∈ I, (sumRows rows fun row => row.gRate b (k b)) ∈ Icc (-D) U) ∧
    ((U ≤ 0 ∧ D ≤ G) ∨ ∃ (f μ : ℝ) (most least : Row → ℝ), 0 < μ ∧ max U D ≤ f * μ ∧ max U D ^ 2 / (2 * μ) ≤ G ∧
      μ ≤ gLeast rows f most least ∧
      (∀ b ∈ I, ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → k b * ageSize row.aliveAt q b ≤ most row) ∧
      ∀ b ∈ I, ∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < least row ∧ least row ≤ k b * ageSize row.l r b)

/-- It bends down in the rate, row by row. -/
lemma Row.gBendsInRate_nonneg {row : Row} (h : row.Legal) (b : ℝ) {k : ℝ} (hk : 0 < k) : 0 ≤ row.gBendsInRate b k := by
  obtain ⟨hn, -, hls, hstop, hlr, hkind⟩ := Row.parts h
  refine mul_nonneg hn.le ?_
  generalize row.goneBy = q at *
  generalize row.r = r at *
  rcases hkind with ⟨h1, h2, -⟩ | ⟨h1, h2⟩
  · rw [h1, h2]
    induction r with
    | top => simp [onEnd]
    | coe r =>
      have := chiOf_nonneg (mul_pos hk (ageSize_pos (WithTop.coe_lt_coe.mp hlr) b))
      simp only [onEnd]; linarith
  · rw [h1]
    induction r with
    | top =>
      induction q with
      | top => simp [onEnd]
      | coe q => simp only [onEnd]; linarith [chiOf_le_one (k * ageSize row.aliveAt q b)]
    | coe r =>
      induction q with
      | top => exact absurd h2 (not_le.mpr (WithTop.coe_lt_top r))
      | coe q =>
        have k1 := mul_pos hk (ageSize_pos (WithTop.coe_lt_coe.mp hstop) b)
        have := chiOf_mono k1 (mul_le_mul_of_nonneg_left (ageSize_mono hls (WithTop.coe_le_coe.mp h2) b) hk.le)
        simp only [onEnd]; linarith

/-! ## The log-likelihood is that sum -/

lemma gompSurv_step (b k : ℝ) {p q : ℝ} (hpq : p ≤ q) : gompSurv b k q = gompSurv b k p * exp (-(k * ageSize p q b)) := by
  unfold gompSurv
  rw [ageSize_is, ← gompHaz_integral b k hpq, ← exp_add]; congr 1; ring

lemma log_gompBetween (b : ℝ) {k : ℝ} (hk : 0 < k) {p : ℝ} {q : WithTop ℝ} (hpq : (p : WithTop ℝ) < q) :
    0 < gompBetween b k p q ∧ log (gompBetween b k p q) = -gompHaz b k p + onEnd (fun q => log (1 - exp (-(k * ageSize p q b)))) q := by
  induction q with
  | top => exact ⟨exp_pos _, by simp [gompBetween, gompSurv, onEnd]⟩
  | coe q =>
    have hpq : p < q := WithTop.coe_lt_coe.mp hpq
    have h0 := fail_pos (mul_pos hk (ageSize_pos hpq b))
    have e : gompBetween b k p q = gompSurv b k p * (1 - exp (-(k * ageSize p q b))) := by
      show gompSurv b k p - gompSurv b k q = _
      rw [gompSurv_step b k hpq.le]; ring
    have hS : 0 < gompSurv b k p := exp_pos _
    refine ⟨by rw [e]; exact mul_pos hS h0, ?_⟩
    rw [e, log_mul hS.ne' h0.ne']
    unfold gompSurv; rw [log_exp]; rfl

lemma gompLogLik_eq {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (b : ℝ) {k : ℝ} (hk : 0 < k) :
    gompLogLik rows b k = sumRows rows fun row => row.gValue b k := by
  refine sumRows_congr fun row hr => ?_
  obtain ⟨-, -, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
  rw [(log_gompBetween b hk hlr).2]
  unfold Row.gValue
  have hz := gompHaz_integral b k hls
  rw [← ageSize_is] at hz
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x =>
    simp only [Row.gompSeen, Row.exact, Row.aliveAt, Row.goneBy] at hz ⊢
    have : log (gompDens b k x) = log k + b * x - gompHaz b k x := by
      unfold gompDens; rw [log_mul (by positivity) (exp_pos _).ne', log_mul hk.ne' (exp_pos _).ne', log_exp, log_exp]; ring
    rw [this]; simp only [onEnd]; linear_combination -n * hz
  | running x =>
    have k1 := (log_gompBetween b hk hstop).2
    simp only [Row.gompSeen, Row.exact, Row.aliveAt, Row.goneBy] at hz k1 ⊢
    rw [k1]; linear_combination -n * hz
  | failedBy x =>
    have k1 := (log_gompBetween b hk hstop).2
    simp only [Row.gompSeen, Row.exact, Row.aliveAt, Row.goneBy] at hz k1 ⊢
    rw [k1]; linear_combination -n * hz
  | failedBetween a c =>
    have k1 := (log_gompBetween b hk hstop).2
    simp only [Row.gompSeen, Row.exact, Row.aliveAt, Row.goneBy] at hz k1 ⊢
    rw [k1]; linear_combination -n * hz

/-- **A ceiling from any rates.** At each shape of `I` some rate `k` is taken. If the log-likelihood there is at most `W`, and another rate
adds at most `G`, no Gompertz with a shape in `I` is above `W + G`. -/
theorem gompertz_ceiling_from_rates {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {I : Set ℝ}
    {k : ℝ → ℝ} (hk : ∀ b ∈ I, 0 < k b) {W G : ℝ} (hW : ∀ b ∈ I, (sumRows rows fun row => row.gValue b (k b)) ≤ W)
    (hG : GGainAtMost rows I k G) : ∀ b ∈ I, ∀ rate, 0 < rate → gompLogLik rows b rate ≤ W + G := by
  obtain ⟨U, D, hS, hG⟩ := hG
  intro b hb rate hrate
  have hk := hk b hb
  have hW := hW b hb
  set κ := k b with hκ
  -- in the rate, counted from that of the line
  set g : ℝ → ℝ := fun x => sumRows rows fun row => row.gValue b (x * κ) with hg
  have d1 : ∀ x, 0 < x → HasDerivAt g (sumRows rows fun row => row.gRate b (x * κ) / x) x := fun x hx =>
    hasDeriv_sumRows (F := fun row x => row.gValue b (x * κ)) (F' := fun row x => row.gRate b (x * κ) / x)
      fun row hr => (Row.hasDeriv_gRateIn (h row hr) hk hx).1
  have d2 : ∀ x, 0 < x → HasDerivAt (fun x => sumRows rows fun row => row.gRate b (x * κ) / x)
      (sumRows rows fun row => -(row.gBendsInRate b (x * κ) / x ^ 2)) x := fun x hx =>
    hasDeriv_sumRows (F := fun row x => row.gRate b (x * κ) / x)
      (F' := fun row x => -(row.gBendsInRate b (x * κ) / x ^ 2))
      fun row hr => (Row.hasDeriv_gRateIn (h row hr) hk hx).2
  have hc : ConcaveOn ℝ (Ioi 0) g := by
    apply concaveOn_of_hasDerivWithinAt2_nonpos (convex_Ioi 0) (f' := fun x => sumRows rows fun row => row.gRate b (x * κ) / x)
      (f'' := fun x => sumRows rows fun row => -(row.gBendsInRate b (x * κ) / x ^ 2))
    · exact fun x hx => (d1 x hx).continuousAt.continuousWithinAt
    · intro x hx; rw [interior_Ioi] at hx ⊢; exact (d1 x hx).hasDerivWithinAt
    · intro x hx; rw [interior_Ioi] at hx ⊢; exact (d2 x hx).hasDerivWithinAt
    · intro x hx
      rw [interior_Ioi] at hx
      have hx : 0 < x := hx
      rw [sumRows_neg]
      refine neg_nonpos.mpr (List.sum_nonneg fun y hy => ?_)
      obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
      exact div_nonneg (Row.gBendsInRate_nonneg (h row hr) b (mul_pos hx hk)) (sq_nonneg x)
  have s1 : (sumRows rows fun row => row.gRate b (1 * κ) / 1) ∈ Icc (-D) U := by
    simpa only [one_mul, div_one] using hS b hb
  have gain : ∀ x, 0 < x → g x ≤ g 1 + G := by
    intro x hx
    rcases hG with ⟨hU, hD⟩ | ⟨f, μ, most, least, hμ, hsf, hval, hbend, hmost, hleast⟩
    · exact (gain_falling hc (d1 1 one_pos) (s1.2.trans hU) s1.1 hx).trans (by linarith)
    · refine (gain_any hμ hc d1 d2 (fun y hy hyf => ?_) (abs_le.mpr ⟨?_, ?_⟩) hsf hx).trans (by linarith)
      · rw [sumRows_neg]
        exact neg_le_neg (hbend.trans (gLeast_le h hk hy hyf (hmost b hb) (hleast b hb)))
      · linarith [s1.1, le_max_right U D]
      · linarith [s1.2, le_max_left U D]
  have h3 := gain (rate / κ) (by positivity)
  have h4 : g 1 = sumRows rows fun row => row.gValue b κ := by simp only [hg, one_mul]
  have h5 : g (rate / κ) = gompLogLik rows b rate := by
    rw [gompLogLik_eq h b hrate, hg]; simp only [div_mul_cancel₀ _ hk.ne']
  rw [h4, h5] at h3
  linarith

/-- **A ceiling over a strip of shapes**, Theorems 10a and 10b for a Gompertz, for rows of every kind in every window. The strip goes from `lo` to `hi`, of any sign, `m` is in it, and `log k` is on the line `c₀ + c₁ (b - m)`.

* `V` is at least the log-likelihood at `m` on the line.
* `R` is at least the rise along the line on either side of `m`: `Ap` and `Am` bound the slope at `m` and minus that slope, and
  `M` the second derivative all over the strip.
* `G` is at least what another rate adds (`GGainAtMost`).

Then no Gompertz with a shape in the strip has a log-likelihood above `V + R + G`, whatever its rate. -/
theorem gompertz_ceiling_over_strip {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {lo hi m c₀ c₁ V R G Ap Am M : ℝ} (hm : m ∈ Icc lo hi)
    (hV : (sumRows rows fun row => row.gValue m (exp c₀)) ≤ V)
    (hAp0 : 0 ≤ Ap) (hAm0 : 0 ≤ Am)
    (hAp : (sumRows rows fun row => row.gAlong c₁ m (exp c₀)) ≤ Ap)
    (hAm : -Am ≤ sumRows rows fun row => row.gAlong c₁ m (exp c₀))
    (hM : ∀ b ∈ Icc lo hi, (sumRows rows fun row => row.gBends c₁ b (lineK c₀ c₁ m b)) ≤ M)
    (hRp : sideRise Ap M (hi - m) ≤ R) (hRm : sideRise Am M (m - lo) ≤ R)
    (hG : GGainAtMost rows (Icc lo hi) (lineK c₀ c₁ m) G) :
    ∀ b ∈ Icc lo hi, ∀ rate, 0 < rate → gompLogLik rows b rate ≤ V + R + G := by
  have em : lineK c₀ c₁ m m = exp c₀ := by simp [lineK]
  -- on the line
  have line : ∀ b ∈ Icc lo hi, (sumRows rows fun row => row.gValue b (lineK c₀ c₁ m b)) ≤ V + R := by
    intro b hb
    have h1 := below_parabola (G := fun b => sumRows rows fun row => row.gValue b (lineK c₀ c₁ m b))
      (G' := fun b => sumRows rows fun row => row.gAlong c₁ b (lineK c₀ c₁ m b))
      (G'' := fun b => sumRows rows fun row => row.gBends c₁ b (lineK c₀ c₁ m b)) (convex_Icc lo hi) hm hb
      (fun x _ => hasDeriv_sumRows (F := fun row b => row.gValue b (lineK c₀ c₁ m b))
        (F' := fun row b => row.gAlong c₁ b (lineK c₀ c₁ m b)) fun row hr =>
        Row.hasDeriv_gValue (h row hr) (hasDeriv_lineK c₀ c₁ m x) (lineK_pos _ _ _ _))
      (fun x _ => hasDeriv_sumRows (F := fun row b => row.gAlong c₁ b (lineK c₀ c₁ m b))
        (F' := fun row b => row.gBends c₁ b (lineK c₀ c₁ m b)) fun row hr =>
        Row.hasDeriv_gAlong (h row hr) (hasDeriv_lineK c₀ c₁ m x) (lineK_pos _ _ _ _)) hM
    simp only [em] at h1
    rcases le_total m b with hmb | hbm
    · have h2 := (side_ceiling (M := M) hAp0 hAp (sub_nonneg.mpr hmb) (sub_le_sub_right hb.2 m)).1
      linarith
    · have h2 := (side_ceiling (M := M) (s := -sumRows rows fun row => row.gAlong c₁ m (exp c₀)) hAm0 (by linarith)
        (sub_nonneg.mpr hbm) (sub_le_sub_left hb.1 m)).1
      have e : (m - b) ^ 2 = (b - m) ^ 2 := by ring
      rw [e] at h2
      linarith
  exact gompertz_ceiling_from_rates h (fun b _ => lineK_pos c₀ c₁ m b) line hG

/-! ## Over a strip, from its ends or from its middle -/

/-- The mean age rises with the shape. -/
lemma ageTilt_mono {p q b c : ℝ} (hpq : p < q) (hbc : b ≤ c) : ageTilt p q b ≤ ageTilt p q c :=
  monotone_of_deriv_nonneg (fun x => (hasDeriv_ageTilt hpq x).differentiableAt) (fun x => by
    rw [(hasDeriv_ageTilt hpq x).deriv]
    exact div_nonneg (integral_nonneg fun t => mul_nonneg (sq_nonneg _) (exp_pos _).le) (ageSize_pos hpq x).le) hbc

/-- On `exp (age)` it is the stretch of a Weibull. -/
lemma ageSize_haz {p q b : ℝ} (hpq : p < q) (hb : 0 < b) : ageSize p q b = hazSize (exp p) (exp q) b := by
  have h := hazSize_is (exp_pos p) (exp_lt_exp.mpr hpq) hb
  rw [log_exp, log_exp, intervalIntegral.integral_of_le hpq.le, integral_Ioc_eq_integral_Ioo] at h
  rw [ageSize_is, h]

lemma ageTilt_haz {p q b : ℝ} (hpq : p < q) (hb : 0 < b) : ageTilt p q b = ageMean (exp p) (exp q) b := by
  have h1 := hasDeriv_ageSize hpq b
  have h2 := (hasDeriv_hazSize (exp_pos p).le (exp_lt_exp.mpr hpq) hb).congr_of_eventuallyEq
    (Filter.eventually_of_mem (Ioi_mem_nhds hb) fun x hx => ageSize_haz hpq hx)
  have e := h1.unique h2
  rw [ageSize_haz hpq hb] at e
  exact mul_left_cancel₀ (hazSize_pos (exp_pos p).le (exp_lt_exp.mpr hpq) hb).ne' e

lemma ageSpread_haz {p q b : ℝ} (hpq : p < q) (hb : 0 < b) : ageSpread p q b = (q - p) ^ 2 * (chiOf (b * (q - p)) / (b * (q - p)) ^ 2) := by
  have h2 := (hasDeriv_ageMean (exp_pos p).le (exp_lt_exp.mpr hpq) hb).congr_of_eventuallyEq
    (Filter.eventually_of_mem (Ioi_mem_nhds hb) fun x hx => ageTilt_haz hpq hx)
  rw [(hasDeriv_ageTilt hpq b).unique h2, ageVar_eq (exp_pos p) (exp_lt_exp.mpr hpq) hb, log_exp, log_exp]

/-- Turned round. -/
lemma ageSize_turn (p q b : ℝ) : ageSize p q (-b) = ageSize (-q) (-p) b := by
  rcases le_or_gt p q with h | h
  · rw [ageSize_is, ageSize_is, ← integral_Ioc_eq_integral_Ioo, ← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le h,
      ← intervalIntegral.integral_of_le (neg_le_neg h), ← intervalIntegral.integral_comp_neg fun t => exp (b * t)]
    simp only [neg_mul, mul_neg]
  · rw [ageSize_is, ageSize_is, Ioo_eq_empty (by linarith), Ioo_eq_empty (by linarith)]; simp

lemma ageTilt_turn {p q : ℝ} (hpq : p < q) (b : ℝ) : ageTilt p q (-b) = -ageTilt (-q) (-p) b := by
  have h1 := (hasDeriv_ageSize hpq (-b)).comp b (hasDerivAt_neg b)
  have h2 := (hasDeriv_ageSize (neg_lt_neg hpq) b).congr_of_eventuallyEq (Eventually.of_forall fun x => (ageSize_turn p q x : (ageSize p q ∘ Neg.neg) x = _))
  have e := h1.unique h2
  rw [ageSize_turn] at e
  have := (ageSize_pos (neg_lt_neg hpq) b).ne'
  exact mul_left_cancel₀ this (by linarith)

lemma ageSpread_turn {p q : ℝ} (hpq : p < q) (b : ℝ) : ageSpread p q (-b) = ageSpread (-q) (-p) b := by
  have h1 := (hasDeriv_ageTilt hpq (-b)).comp b (hasDerivAt_neg b)
  have h2 := (hasDeriv_ageTilt (neg_lt_neg hpq) b).neg.congr_of_eventuallyEq (Eventually.of_forall fun x => (ageTilt_turn hpq x : (ageTilt p q ∘ Neg.neg) x = _))
  have e := h1.unique h2
  linarith

/-- The variance is the same for a shape and its opposite. -/
lemma ageSpread_even {p q : ℝ} (hpq : p < q) (b : ℝ) : ageSpread p q (-b) = ageSpread p q b := by
  have pos : ∀ {b : ℝ}, 0 < b → ageSpread p q (-b) = ageSpread p q b := fun {b} hb => by
    rw [ageSpread_turn hpq, ageSpread_haz (neg_lt_neg hpq) hb, ageSpread_haz hpq hb, show -p - -q = q - p by ring]
  rcases lt_trichotomy b 0 with h | rfl | h
  · have := pos (neg_pos.mpr h); rw [neg_neg] at this; exact this.symm
  · rw [neg_zero]
  · exact pos h

lemma ageSpread_continuous {p q : ℝ} (hpq : p < q) (b : ℝ) : ContinuousAt (ageSpread p q) b :=
  (hasDeriv_tiltVar (age_there p q b) (ageSize_pos hpq b) (Eventually.of_forall fun x => ⟨age_there p q x, ageSize_pos hpq x⟩)).continuousAt

/-- **It falls as the shape goes away from 0**, on either side, from a twelfth of the length squared. -/
lemma ageSpread_anti {p q b c : ℝ} (hpq : p < q) (h : |b| ≤ |c|) : ageSpread p q c ≤ ageSpread p q b ∧ ageSpread p q b ≤ (q - p) ^ 2 / 12 := by
  have w : 0 < q - p := by linarith
  have ab : ∀ b, ageSpread p q b = ageSpread p q |b| := fun b => by
    rcases abs_choice b with e | e <;> rw [e]
    exact (ageSpread_even hpq b).symm
  have a1 : ∀ {b c : ℝ}, 0 < b → b ≤ c → ageSpread p q c ≤ ageSpread p q b := fun {b c} hb hbc => by
    rw [ageSpread_haz hpq hb, ageSpread_haz hpq (hb.trans_le hbc)]
    exact mul_le_mul_of_nonneg_left (chiSq_anti (mul_pos hb w) (mul_le_mul_of_nonneg_right hbc w.le)) (sq_nonneg _)
  have a2 : ∀ {b : ℝ}, 0 < b → ageSpread p q b ≤ (q - p) ^ 2 / 12 := fun {b} hb => by
    have h := chiOf_le (mul_pos hb w)
    have h2 : chiOf (b * (q - p)) / (b * (q - p)) ^ 2 ≤ 1 / 12 := by rw [div_le_iff₀ (by positivity)]; linarith
    rw [ageSpread_haz hpq hb]; linarith [mul_le_mul_of_nonneg_left h2 (sq_nonneg (q - p))]
  have lim : Tendsto (ageSpread p q) (𝓝[>] 0) (𝓝 (ageSpread p q 0)) := (ageSpread_continuous hpq 0).tendsto.mono_left nhdsWithin_le_nhds
  have z1 : ∀ {c : ℝ}, 0 < c → ageSpread p q c ≤ ageSpread p q 0 := fun {c} hc =>
    ge_of_tendsto lim (by filter_upwards [Ioo_mem_nhdsGT hc] with x hx using a1 hx.1 hx.2.le)
  have z2 : ageSpread p q 0 ≤ (q - p) ^ 2 / 12 := le_of_tendsto lim (by filter_upwards [self_mem_nhdsWithin] with x hx using a2 hx)
  rw [ab b, ab c]
  rcases (abs_nonneg b).eq_or_lt with hb | hb
  · rw [← hb]
    refine ⟨?_, z2⟩
    rcases (abs_nonneg c).eq_or_lt with hc | hc
    · rw [← hc]
    · exact z1 hc
  · exact ⟨a1 hb h, a2 hb⟩

/-- The log of a hazard on the line, from the middle: its slope is `c₁` and the mean age, somewhere on the strip. -/
theorem log_age_from_middle {p q lo hi m c₀ c₁ : ℝ} (hpq : p < q) (hm : m ∈ Icc lo hi)
    {b : ℝ} (hb : b ∈ Icc lo hi) : ∃ x ∈ Icc lo hi, log (lineK c₀ c₁ m b * ageSize p q b) =
      log (exp c₀ * ageSize p q m) + (b - m) * (c₁ + ageTilt p q x) := by
  have d : ∀ x, HasDerivAt (fun b => log (lineK c₀ c₁ m b * ageSize p q b)) (c₁ + ageTilt p q x) x := fun x => by
    have hz := mul_pos (lineK_pos c₀ c₁ m x) (ageSize_pos hpq x)
    refine ((hasDeriv_gHaz (hasDeriv_lineK c₀ c₁ m x) hpq.le).log hz.ne').congr_deriv ?_
    exact mul_div_cancel_left₀ _ hz.ne'
  have em : lineK c₀ c₁ m m = exp c₀ := by simp [lineK]
  rcases lt_trichotomy b m with hlt | rfl | hgt
  · obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope _ _ hlt (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => d x)
    refine ⟨x, ⟨by linarith [hx.1, hb.1], by linarith [hx.2, hm.2]⟩, ?_⟩
    rw [e, em]; have : m - b ≠ 0 := by linarith
    field_simp; ring
  · exact ⟨b, hb, by rw [em]; ring⟩
  · obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope _ _ hgt (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => d x)
    refine ⟨x, ⟨by linarith [hx.1, hm.1], by linarith [hx.2, hb.2]⟩, ?_⟩
    rw [e, em]; have : b - m ≠ 0 := by linarith
    field_simp; ring

/-! ## Shapes above 0 -/

lemma gEnd_top (f : ℝ → ℝ) : onEnd f ⊤ = 0 := rfl
lemma gEnd_coe (f : ℝ → ℝ) (q : ℝ) : onEnd f (q : WithTop ℝ) = f q := rfl

/-- The row on `exp (age)`. -/
noncomputable def Row.onExp (row : Row) : Row where
  seen := match row.seen with
    | .failedAt x => .failedAt (exp x)
    | .running x => .running (exp x)
    | .failedBy x => .failedBy (exp x)
    | .failedBetween a b => .failedBetween (exp a) (exp b)
  l := exp row.l
  r := row.r.map exp
  n := row.n

lemma Row.onExp_legal {row : Row} (h : row.Legal) : row.onExp.Legal := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, -, h⟩ := h
  refine ⟨hn, (exp_pos l).le, ?_⟩
  have le : ∀ {x : ℝ}, (x : WithTop ℝ) ≤ r → ((exp x : ℝ) : WithTop ℝ) ≤ r.map exp := fun {x} hx => by
    induction r with
    | top => exact le_top
    | coe r => exact WithTop.coe_le_coe.mpr (exp_le_exp.mpr (WithTop.coe_le_coe.mp hx))
  have lt : ∀ {x : ℝ}, (x : WithTop ℝ) < r → ((exp x : ℝ) : WithTop ℝ) < r.map exp := fun {x} hx => by
    induction r with
    | top => exact WithTop.coe_lt_top _
    | coe r => exact WithTop.coe_lt_coe.mpr (exp_lt_exp.mpr (WithTop.coe_lt_coe.mp hx))
  cases seen with
  | failedAt x => exact ⟨exp_lt_exp.mpr h.1, le h.2⟩
  | running x => exact ⟨exp_le_exp.mpr h.1, lt h.2⟩
  | failedBy x => exact ⟨exp_lt_exp.mpr h.1, le h.2⟩
  | failedBetween a b => exact ⟨exp_le_exp.mpr h.1, exp_lt_exp.mpr h.2.1, le h.2.2⟩

/-- **With a shape above 0 a Gompertz is a Weibull on `exp (age)`**, with the same shape, but for a number that no parameter is in. So the ceilings for large shapes of a Weibull (`CeilingEnds.lean`) are ceilings for a Gompertz. -/
theorem gompertz_is_weibull {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {b rate : ℝ} (hb : 0 < b) (hrate : 0 < rate) :
    gompLogLik rows b rate = logLik (rows.map Row.onExp) (scaleAt b (rate / b)) b + sumRows rows fun row => row.n * (row.exact * row.aliveAt) := by
  have h' : ∀ row ∈ rows.map Row.onExp, row.Legal := fun row hr => by
    obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hr
    exact Row.onExp_legal (h w hw)
  have e := logLik_sumRows h' hb hrate
  unfold rateLik at e
  rw [gompLogLik_eq h b hrate, e]
  unfold sumRows
  rw [List.map_map, ← List.sum_map_add]
  refine congrArg List.sum (List.map_congr_left fun row hr => ?_)
  obtain ⟨-, -, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
  have ends : ∀ {p : ℝ} {q : WithTop ℝ}, (p : WithTop ℝ) < q → onEnd (fun q => log (1 - exp (-(rate * hazSize (exp p) q b)))) (q.map exp) =
      onEnd (fun q => log (1 - exp (-(rate * ageSize p q b)))) q := fun {p q} hpq => by
    induction q with
    | top => rw [WithTop.map_top, gEnd_top, gEnd_top]
    | coe q => rw [WithTop.map_coe, gEnd_coe, gEnd_coe, ageSize_haz (WithTop.coe_lt_coe.mp hpq) hb]
  have e0 : ageSize row.l row.aliveAt b = hazSize (exp row.l) (exp row.aliveAt) b := by
    rcases hls.eq_or_lt with e | e
    · rw [← e, ageSize_self]; simp [hazSize]
    · exact ageSize_haz e hb
  have f1 : row.onExp.aliveAt = exp row.aliveAt := by obtain ⟨seen, l, r, n⟩ := row; cases seen <;> rfl
  have f2 : row.onExp.goneBy = row.goneBy.map exp := by obtain ⟨seen, l, r, n⟩ := row; cases seen <;> rfl
  have f3 : row.onExp.exact = row.exact := by obtain ⟨seen, l, r, n⟩ := row; cases seen <;> rfl
  simp only [Function.comp]
  unfold Row.gValue Row.valueAt
  rw [f1, f2, f3, show row.onExp.r = row.r.map exp from rfl, show row.onExp.l = exp row.l from rfl, show row.onExp.n = row.n from rfl, ends hstop, ends hlr, e0, log_exp]
  ring

/-! ## Shapes far below 0 -/

open Classical in
/-- What a row adds at most at all shapes from `-B` down (Theorem 12), with `lam` the hazard that is to come from the age `l0` on. -/
noncomputable def Row.steepDown (B l0 lam : ℝ) (row : Row) : ℝ :=
  if row.l < row.aliveAt ∧ (row.exact = 1 ∨ row.goneBy ≠ ⊤) then
    -(B * (row.aliveAt - row.l)) - log (1 - exp (-(B * (row.aliveAt - row.l)))) + row.exact * log B
  else if row.aliveAt = row.l ∧ row.r = ⊤ ∧ row.goneBy ≠ ⊤ then log (1 - exp (-(lam * exp (-(B * (row.l - l0))))))
  else if row.l = l0 ∧ row.goneBy = ⊤ then -(lam * (1 - exp (-(B * (row.aliveAt - l0)))))
  else 0

lemma ageSize_steep {beta : ℝ} (hb : 0 < beta) {p q : ℝ} (hpq : p ≤ q) : ageSize p q (-beta) = exp (-(beta * p)) / beta * (1 - exp (-(beta * (q - p)))) := by
  rw [ageSize_is, ← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le hpq]
  have d : ∀ t ∈ uIcc p q, HasDerivAt (fun t => -(exp (-beta * t) / beta)) (exp (-beta * t)) t := fun t _ =>
    (((((hasDerivAt_id t).const_mul (-beta)).exp).div_const beta).neg).congr_deriv (by simp only [id]; field_simp)
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d (Continuous.intervalIntegrable (by fun_prop) _ _)]
  have e : exp (-beta * q) = exp (-(beta * p)) * exp (-(beta * (q - p))) := by rw [← exp_add]; congr 1; ring
  rw [e, show -beta * p = -(beta * p) by ring]; ring

/-- `log (beta) - log (exp (beta d) - 1)`, and without the first, fall. -/
lemma steep_falls {B beta d ex : ℝ} (hB : 0 < B) (hBb : B ≤ beta) (hd : 0 < d) (hex : ex = 0 ∨ ex = 1 ∧ 1 ≤ B * d) :
    -(beta * d) - log (1 - exp (-(beta * d))) + ex * log beta ≤ -(B * d) - log (1 - exp (-(B * d))) + ex * log B := by
  have hb := hB.trans_le hBb
  have form : ∀ {z : ℝ}, 0 < z → -z - log (1 - exp (-z)) = -log (exp z - 1) := fun {z} hz => by
    have e : exp z - 1 = exp z * (1 - exp (-z)) := by rw [mul_sub, ← exp_add]; simp
    rw [e, log_mul (exp_pos _).ne' (fail_pos hz).ne', log_exp]; ring
  rw [form (mul_pos hb hd), form (mul_pos hB hd)]
  set r := beta / B with hr
  have r1 : 1 ≤ r := (one_le_div hB).mpr hBb
  have r0 : 0 < r := by linarith
  have eb : beta = r * B := by rw [hr]; field_simp
  have z0 := mul_pos hB hd
  rw [eb, log_mul r0.ne' hB.ne', show r * B * d = r * (B * d) by ring]
  have lr : log r ≤ r - 1 := log_le_sub_one_of_pos r0
  generalize B * d = z at *
  have big := expm1_pos z0
  have k : exp ((r - 1) * z) * (exp z - 1) ≤ exp (r * z) - 1 := by
    have : exp ((r - 1) * z) * exp z = exp (r * z) := by rw [← exp_add]; congr 1; ring
    have h1 : 1 ≤ exp ((r - 1) * z) := one_le_exp (mul_nonneg (by linarith) z0.le)
    nlinarith
  have := log_le_log (mul_pos (exp_pos _) big) k
  rw [log_mul (exp_pos _).ne' big.ne', log_exp] at this
  rcases hex with rfl | ⟨rfl, h1⟩
  · nlinarith [mul_nonneg (sub_nonneg.mpr r1) z0.le]
  · nlinarith [mul_nonneg (sub_nonneg.mpr r1) (sub_nonneg.mpr h1)]

lemma row_steep {row : Row} (h : row.Legal) {B l0 beta k : ℝ} (hB : 0 < B) (hBb : B ≤ beta) (hk : 0 < k) (hl0 : l0 ≤ row.l)
    (hex : row.exact = 1 → 1 ≤ B * (row.aliveAt - row.l)) :
    row.gValue (-beta) k ≤ row.n * row.steepDown B l0 (k * (exp (-(beta * l0)) / beta)) := by
  obtain ⟨hn, -, hls, hstop, hlr, hkind⟩ := Row.parts h
  have hb := hB.trans_le hBb
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  -- the hazard that is to come from an age on
  set tot : ℝ → ℝ := fun x => k * (exp (-(beta * x)) / beta) with htot
  have tpos : ∀ x, 0 < tot x := fun x => by simp only [htot]; positivity
  have size : ∀ p q : ℝ, p ≤ q → k * ageSize p q (-beta) = tot p * (1 - exp (-(beta * (q - p)))) := fun p q hpq => by
    rw [ageSize_steep hb hpq]; simp only [htot]; ring
  have step : ∀ p q : ℝ, tot q = tot p * exp (-(beta * (q - p))) := fun p q => by
    simp only [htot]
    have : exp (-(beta * q)) = exp (-(beta * p)) * exp (-(beta * (q - p))) := by rw [← exp_add]; congr 1; ring
    rw [this]; ring
  have small : ∀ p q : ℝ, p ≤ q → k * ageSize p q (-beta) ≤ tot p := fun p q hpq => by
    rw [size p q hpq]; exact mul_le_of_le_one_right (tpos p).le (by linarith [exp_pos (-(beta * (q - p)))])
  -- a range in its window is not more than certain
  have hz0 : 0 ≤ k * ageSize row.l row.aliveAt (-beta) := by
    rcases hls.eq_or_lt with e | e
    · rw [← e, ageSize_self, mul_zero]
    · exact (mul_pos hk (ageSize_pos e _)).le
  have logs : ∀ z : ℝ, 0 < z → log (1 - exp (-z)) ≤ 0 := fun z hz => log_nonpos (fail_pos hz).le (by linarith [exp_pos (-z)])
  have share : row.exact = 0 → onEnd (fun q => log (1 - exp (-(k * ageSize row.aliveAt q (-beta))))) row.goneBy -
      onEnd (fun r => log (1 - exp (-(k * ageSize row.l r (-beta))))) row.r ≤ 0 := fun e0 => by
    have h2 : row.goneBy ≤ row.r := by
      rcases hkind with ⟨h1, -, -⟩ | ⟨-, h2⟩
      · rw [e0] at h1; exact absurd h1 zero_ne_one
      · exact h2
    generalize row.goneBy = q at *
    generalize row.r = r at *
    induction q with
    | top => rw [top_le_iff.mp h2]; simp [onEnd]
    | coe q =>
      have k1 := mul_pos hk (ageSize_pos (WithTop.coe_lt_coe.mp hstop) (-beta))
      induction r with
      | top => simp only [onEnd, sub_zero]; exact logs _ k1
      | coe r =>
        simp only [onEnd]
        exact sub_nonpos.mpr (logFail_mono k1 (mul_le_mul_of_nonneg_left (ageSize_mono hls (WithTop.coe_le_coe.mp h2) _) hk.le))
  unfold Row.steepDown
  split_ifs with c1 c2 c3
  · -- starts inside its window and ends
    obtain ⟨hd, he⟩ := c1
    set d := row.aliveAt - row.l with hdd
    have d0 : 0 < d := by linarith
    set z := tot row.l with hz
    have z0 : 0 < z := tpos _
    set c := 1 - exp (-(beta * d)) with hc
    have c0 : 0 < c := fail_pos (mul_pos hb d0)
    have e0 : k * ageSize row.l row.aliveAt (-beta) = z * c := size _ _ hls
    -- the window
    have win : -onEnd (fun r => log (1 - exp (-(k * ageSize row.l r (-beta))))) row.r ≤ -log (1 - exp (-(z * c))) := by
      have hr : (row.aliveAt : WithTop ℝ) ≤ row.r := by
        rcases hkind with ⟨-, -, -⟩ | ⟨-, h2⟩
        · obtain ⟨seen, l, r, n⟩ := row
          obtain ⟨-, -, h⟩ := h
          cases seen with
          | failedAt x => exact h.2
          | running x => exact h.2.le
          | failedBy x => exact (WithTop.coe_le_coe.mpr h.1.le).trans h.2
          | failedBetween a b => exact (WithTop.coe_le_coe.mpr h.2.1.le).trans h.2.2
        · exact hstop.le.trans h2
      have k1 := logs _ (mul_pos z0 c0)
      generalize row.r = r at *
      induction r with
      | top => simp only [onEnd]; linarith
      | coe r =>
        simp only [onEnd]
        refine neg_le_neg (logFail_mono (mul_pos z0 c0) ?_)
        rw [← e0]
        exact mul_le_mul_of_nonneg_left (ageSize_mono le_rfl (WithTop.coe_le_coe.mp hr) _) hk.le
    -- what all of them come to
    have core : -(z * c) + log z - beta * d - log (1 - exp (-(z * c))) ≤ -(beta * d) - log c := by
      have zc := mul_pos z0 c0
      have e' : ∀ w : ℝ, exp w - 1 = exp w * (1 - exp (-w)) := fun w => by rw [mul_sub, ← exp_add]; simp
      have e := e' (z * c)
      have k1 := log_le_log zc (by linarith [add_one_le_exp (z * c)] : z * c ≤ exp (z * c) - 1)
      rw [e, log_mul (exp_pos _).ne' (fail_pos zc).ne', log_exp, log_mul z0.ne' c0.ne'] at k1
      linarith
    have tp : log (tot row.aliveAt) = log z - beta * d := by
      rw [step row.l row.aliveAt, log_mul z0.ne' (exp_pos _).ne', log_exp]; ring
    have fall := steep_falls (ex := row.exact) hB hBb d0 (by
      rcases hkind with ⟨h1, -, -⟩ | ⟨h1, -⟩
      · exact Or.inr ⟨h1, hex h1⟩
      · exact Or.inl h1)
    refine le_trans ?_ fall
    rw [e0]
    rcases hkind with ⟨h1, h2, -⟩ | ⟨h1, h2⟩
    · -- a known age
      rw [h1, h2]
      have k1 : log k + -beta * row.aliveAt = log beta + log (tot row.aliveAt) := by
        rw [← log_mul hb.ne' (tpos _).ne', show beta * tot row.aliveAt = k * exp (-beta * row.aliveAt) by
          simp only [htot]; rw [show -(beta * row.aliveAt) = -beta * row.aliveAt by ring]; field_simp, log_mul hk.ne' (exp_pos _).ne', log_exp]
      rw [k1, tp]
      have e1 : onEnd (fun q => log (1 - exp (-(k * ageSize row.aliveAt q (-beta))))) ⊤ = 0 := rfl
      rw [e1]; linarith
    · rw [h1]
      have g : onEnd (fun q => log (1 - exp (-(k * ageSize row.aliveAt q (-beta))))) row.goneBy ≤ log z - beta * d := by
        have hne := he.resolve_left (by rw [h1]; exact zero_ne_one)
        generalize row.goneBy = q at *
        induction q with
        | top => exact absurd rfl hne
        | coe q =>
          have hq := WithTop.coe_lt_coe.mp hstop
          have k1 := mul_pos hk (ageSize_pos hq (-beta))
          simp only [onEnd]
          rw [← tp]
          refine log_le_log (fail_pos k1) (le_trans ?_ (small _ q hq.le))
          linarith [add_one_le_exp (-(k * ageSize row.aliveAt q (-beta)))]
      linarith
  · -- found failed, in a window without an end
    obtain ⟨e1, e2, e3⟩ := c2
    have ex0 : row.exact = 0 := by
      rcases hkind with ⟨-, h2, -⟩ | ⟨h1, -⟩
      · exact absurd h2 e3
      · exact h1
    rw [ex0, e1, e2, ageSize_self]
    rw [e1] at hstop
    generalize row.goneBy = q at *
    induction q with
    | top => exact absurd rfl e3
    | coe q =>
      have hq := WithTop.coe_lt_coe.mp hstop
      have k1 := mul_pos hk (ageSize_pos hq (-beta))
      simp only [onEnd, zero_mul, mul_zero, sub_zero, zero_add]
      refine logFail_mono k1 ((small _ q hq.le).trans ?_)
      rw [step l0 row.l]
      exact mul_le_mul_of_nonneg_left (exp_le_exp.mpr (by nlinarith)) (tpos l0).le
  · -- still running, watched from the first age
    obtain ⟨e1, e2⟩ := c3
    have ex0 : row.exact = 0 := by
      rcases hkind with ⟨h1, -, h3⟩ | ⟨h1, -⟩
      · exact absurd ⟨h3, Or.inl h1⟩ c1
      · exact h1
    have sh := share ex0
    rw [size _ _ hls, ex0]
    have k1 : tot l0 * (1 - exp (-(B * (row.aliveAt - l0)))) ≤ tot row.l * (1 - exp (-(beta * (row.aliveAt - row.l)))) := by
      rw [e1] at hls ⊢
      refine mul_le_mul_of_nonneg_left ?_ (tpos l0).le
      have : exp (-(beta * (row.aliveAt - l0))) ≤ exp (-(B * (row.aliveAt - l0))) := exp_le_exp.mpr (by nlinarith)
      linarith
    have k2 : k * (exp (-(beta * l0)) / beta) = tot l0 := rfl
    rw [k2]; linarith
  · have ex0 : row.exact = 0 := by
      rcases hkind with ⟨h1, -, h3⟩ | ⟨h1, -⟩
      · exact absurd ⟨h3, Or.inl h1⟩ c1
      · exact h1
    have sh := share ex0
    rw [ex0]; linarith

/-- **Theorem 12.** No unit was watched before the age `l0`. Let `B d ≥ 1` for the time `d` from the entry of each failure at a known age to that age. If the sum of the numbers `Row.steepDown` is at most `v` for every `lam > 0`, then no Gompertz with a shape from `-B` down is above `v`,
whatever its rate. -/
theorem gompertz_ceiling_steep_down {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {B l0 v : ℝ} (hB : 0 < B) (hl0 : ∀ row ∈ rows, l0 ≤ row.l)
    (hex : ∀ row ∈ rows, row.exact = 1 → 1 ≤ B * (row.aliveAt - row.l)) (hv : ∀ lam, 0 < lam → (sumRows rows fun row => row.n * row.steepDown B l0 lam) ≤ v) :
    ∀ b ≤ -B, ∀ rate, 0 < rate → gompLogLik rows b rate ≤ v := by
  intro b hb rate hrate
  have hb' : B ≤ -b := by linarith
  have hb0 := hB.trans_le hb'
  rw [gompLogLik_eq h b hrate]
  refine le_trans (sumRows_le fun row hr => ?_) (hv (rate * (exp (-(-b * l0)) / -b)) (by positivity))
  have := row_steep (beta := -b) (h row hr) hB hb' hrate (hl0 row hr) (hex row hr)
  rwa [neg_neg] at this

end Surpyval

#print axioms Surpyval.gompertz_ceiling_over_strip
#print axioms Surpyval.ageSpread_anti
#print axioms Surpyval.gompertz_ceiling_steep_down
#print axioms Surpyval.gompertz_is_weibull
