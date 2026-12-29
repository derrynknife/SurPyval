import SurpyvalProofs.GompertzRows
import SurpyvalProofs.SolvedManyPeaksCeiling

/-!
# A Gompertz at a held shape is a Weibull with the shape 1, on rows of every kind

For `docs/proofs/solved_gompertz.rst`. The cumulative hazard of a Gompertz (`Gompertz.Hf`) up to the age `y` is `k E(y)`, with `E(y)` the integral of `exp (b t)` from 0 to `y` (`grown`), at every shape `b`, above 0, 0 or below. So on the ages `E(y)` it is an Exponential, that is a Weibull with the shape 1 and the scale `1 / k`.
`stretched b` puts the rows on these ages: legal rows go to legal rows.

* `gomp_lik`: the log-likelihood is that Weibull's, plus `b` times the sum of the known ages at failure.
* So all that is known of a Weibull at one shape holds for a Gompertz at one shape: `gomp_highest`, its highest value.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzRows

open SolvedManyPeaksCeiling

/-- The integral of `exp (b t)` from 0 to `y`. -/
noncomputable def grown (b y : ℝ) : ℝ := if b = 0 then y else (exp (b * y) - 1) / b

lemma haz_grown (b k y : ℝ) : gompHaz b k y = k * grown b y := by
  unfold gompHaz grown; split_ifs <;> ring

lemma grown_zero (b : ℝ) : grown b 0 = 0 := by unfold grown; split_ifs <;> simp

lemma grown_deriv (b y : ℝ) : HasDerivAt (grown b) (exp (b * y)) y := by
  by_cases h : b = 0
  · have : grown b = fun y => y := by funext y; simp [grown, h]
    rw [this, h, zero_mul, exp_zero]; exact hasDerivAt_id' y
  · have : grown b = fun y => (exp (b * y) - 1) / b := by funext y; simp [grown, h]
    rw [this]
    refine ((((hasDerivAt_id y).const_mul b).exp.sub_const 1).div_const b).congr_deriv ?_
    simp only [id]; field_simp

lemma grown_mono (b : ℝ) : StrictMono (grown b) := strictMono_of_deriv_pos fun y => by rw [(grown_deriv b y).deriv]; exact exp_pos _

lemma grown_nonneg (b : ℝ) {y : ℝ} (h : 0 ≤ y) : 0 ≤ grown b y := by rw [← grown_zero b]; exact (grown_mono b).monotone h

/-- The ages stretched. -/
noncomputable def ageOf (b : ℝ) : WithTop ℝ → WithTop ℝ
  | ⊤ => ⊤
  | (y : ℝ) => (grown b y : ℝ)

lemma ageOf_lt (b : ℝ) {x : ℝ} {y : WithTop ℝ} : (grown b x : WithTop ℝ) < ageOf b y ↔ (x : WithTop ℝ) < y := by
  induction y with
  | top => simp [ageOf]
  | coe y => simp only [ageOf, WithTop.coe_lt_coe]; exact (grown_mono b).lt_iff_lt

lemma ageOf_le (b : ℝ) {x : ℝ} {y : WithTop ℝ} : (grown b x : WithTop ℝ) ≤ ageOf b y ↔ (x : WithTop ℝ) ≤ y := by
  induction y with
  | top => simp [ageOf]
  | coe y => simp only [ageOf, WithTop.coe_le_coe]; exact (grown_mono b).le_iff_le

/-- The row on the ages `E(y)`. -/
noncomputable def stretched (b : ℝ) (row : Row) : Row where
  seen := match row.seen with
    | .failedAt x => .failedAt (grown b x)
    | .running x => .running (grown b x)
    | .failedBy x => .failedBy (grown b x)
    | .failedBetween x y => .failedBetween (grown b x) (grown b y)
  l := grown b row.l
  r := ageOf b row.r
  n := row.n

theorem stretched_legal (b : ℝ) {row : Row} (h : row.Legal) : (stretched b row).Legal := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  refine ⟨hn, grown_nonneg b hl, ?_⟩
  cases seen <;> simp only [stretched] at h ⊢
  · exact ⟨grown_mono b h.1, (ageOf_le b).mpr h.2⟩
  · exact ⟨(grown_mono b).monotone h.1, (ageOf_lt b).mpr h.2⟩
  · exact ⟨grown_mono b h.1, (ageOf_le b).mpr h.2⟩
  · exact ⟨(grown_mono b).monotone h.1, grown_mono b h.2.1, (ageOf_le b).mpr h.2.2⟩

/-! ## The likelihood -/

/-- The chance to fail after the age `p` and by `q`; without an end the chance to live longer than `p`, never to fail among it. -/
noncomputable def gBetween (b k p : ℝ) : WithTop ℝ → ℝ
  | ⊤ => gompSurv b k p
  | (q : ℝ) => gompSurv b k p - gompSurv b k q

/-- The chance of what is known, the density for a failure at a known age. -/
noncomputable def gSeen (b k : ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => gompDens b k x
  | .running x => gBetween b k x row.r
  | .failedBy x => gBetween b k row.l x
  | .failedBetween x y => gBetween b k x y

/-- What a row adds. -/
noncomputable def gRow (b k : ℝ) (row : Row) : ℝ := row.n * (log (gSeen b k row) - log (gBetween b k row.l row.r))

/-- **The log-likelihood of a Gompertz** with the shape `b` and the rate `k`, for rows of every kind. -/
noncomputable def gLik (rows : List Row) (b k : ℝ) : ℝ := (rows.map (gRow b k)).sum

/-- The sum of the known ages at failure. -/
noncomputable def sumAges (rows : List Row) : ℝ := (rows.map fun row => row.n * (row.exact * row.aliveAt)).sum

lemma surv_same {k : ℝ} (b y : ℝ) : surv (1 / k) 1 (grown b y) = gompSurv b k y := by
  unfold surv gompSurv; rw [rpow_one, haz_grown]; congr 1; rw [div_div_eq_mul_div, div_one]; ring

lemma between_same {k : ℝ} (b p : ℝ) (q : WithTop ℝ) : between (1 / k) 1 (grown b p) (ageOf b q) = gBetween b k p q := by
  induction q with
  | top => simp only [ageOf, between, gBetween, surv_same]
  | coe q => simp only [ageOf, between, gBetween, surv_same]

lemma dens_same {k : ℝ} (b y : ℝ) : gompDens b k y = exp (b * y) * dens (1 / k) 1 (grown b y) := by
  have e := surv_same (k := k) b y
  unfold surv gompSurv at e
  unfold dens gompDens
  rw [e, sub_self, rpow_zero, one_div_one_div]; ring

lemma row_same {row : Row} (h : row.Legal) (b : ℝ) {k : ℝ} (hk : 0 < k) : gRow b k row = (stretched b row).logLik (1 / k) 1 + b * (row.n * (row.exact * row.aliveAt)) := by
  obtain ⟨seen, l, r, n⟩ := row
  unfold gRow Row.logLik Row.windowChance gSeen Row.seenChance
  cases seen with
  | failedAt x =>
    simp only [stretched, Row.exact, Row.aliveAt, between_same]
    have hd : 0 < dens (1 / k) 1 (grown b x) := dens_pos (by positivity) one_pos (by rw [← grown_zero b]; exact grown_mono b (h.2.1.trans_lt h.2.2.1))
    rw [dens_same, log_mul (exp_pos _).ne' hd.ne', log_exp]; ring
  | running x => simp only [stretched, Row.exact, between_same]; ring
  | failedBy x =>
    have := between_same (k := k) b l (x : WithTop ℝ)
    simp only [ageOf] at this
    simp only [stretched, Row.exact, between_same, this]; ring
  | failedBetween x y =>
    have := between_same (k := k) b x (y : WithTop ℝ)
    simp only [ageOf] at this
    simp only [stretched, Row.exact, between_same, this]; ring

/-- **At a held shape it is a Weibull with the shape 1.** -/
theorem gomp_lik {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (b : ℝ) {k : ℝ} (hk : 0 < k) : gLik rows b k = logLik (rows.map (stretched b)) (1 / k) 1 + b * sumAges rows := by
  unfold gLik logLik sumAges
  rw [List.map_map]
  induction rows with
  | nil => simp
  | cons row rows ih =>
    have := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
    simp only [List.map_cons, List.sum_cons, Function.comp] at this ⊢
    rw [this, row_same (h row List.mem_cons_self) b hk]; simp only [Function.comp_def]; ring

lemma all_legal {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (b : ℝ) : ∀ row ∈ rows.map (stretched b), row.Legal := fun row hr => by
  obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hr; exact stretched_legal b (h r hr')

/-! ## The highest value at a shape -/

/-- `ℓ*(b)`: the highest value over the rates, or the limit as the rate goes to 0 where that is higher. -/
noncomputable def gHighest (rows : List Row) (b : ℝ) : ℝ := sSup (gLik rows b '' Ioi 0)

theorem gomp_highest {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (b : ℝ) {V : ℝ} (hV : IsLUB ((fun alpha => logLik (rows.map (stretched b)) alpha 1) '' Ioi 0) V) :
    IsLUB (gLik rows b '' Ioi 0) (V + b * sumAges rows) ∧ gHighest rows b = highest (rows.map (stretched b)) 1 + b * sumAges rows := by
  have e : gLik rows b '' Ioi 0 = OrderIso.addRight (b * sumAges rows) '' ((fun alpha => logLik (rows.map (stretched b)) alpha 1) '' Ioi 0) := by
    ext y; constructor
    · rintro ⟨k, hk, rfl⟩
      have hk : 0 < k := hk
      exact ⟨_, ⟨1 / k, mem_Ioi.mpr (one_div_pos.mpr hk), rfl⟩, (gomp_lik h b hk).symm⟩
    · rintro ⟨_, ⟨a, ha, rfl⟩, rfl⟩
      have ha : 0 < a := ha
      refine ⟨1 / a, mem_Ioi.mpr (one_div_pos.mpr ha), ?_⟩
      rw [gomp_lik h b (one_div_pos.mpr ha), one_div_one_div]; rfl
  have k : IsLUB (gLik rows b '' Ioi 0) (V + b * sumAges rows) := by
    rw [e]; exact (OrderIso.addRight (b * sumAges rows)).isLUB_image'.mpr hV
  refine ⟨k, ?_⟩
  unfold gHighest highest
  rw [k.sSup_eq, hV.sSup_eq]

end Surpyval.SolvedGompertzRows

#print axioms Surpyval.SolvedGompertzRows.stretched_legal
#print axioms Surpyval.SolvedGompertzRows.gomp_lik
#print axioms Surpyval.SolvedGompertzRows.gomp_highest
