import SurpyvalProofs.SolvedGompertzPieces
import SurpyvalProofs.SolvedManyPeaksNumbers

/-!
# The numbers of Lemma 1 for a Gompertz

Lemma 1 (c) of `docs/proofs/solved_gompertz.rst`, for rows with an exact failure in a window without an end: `gomp_numbers_near_tangent`. The numbers are the same on every stretch of shapes: no `1 / b₀` is in
them. The proof is that of Lemma 2 of the first page (`SolvedManyPeaksNumbers.lean`) along the line on which the log of the rate moves with the middle age, with `1/2` for its `σ`, and `1/12` for the variances.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzNumbers

open SolvedGompertzCurve SolvedGompertzRight SolvedGompertzRate SolvedGompertzPieces SolvedManyPeaksRows SolvedManyPeaksBend SolvedManyPeaksBest SolvedManyPeaksCeiling SolvedManyPeaksRate
open SolvedManyPeaksNumbers (openExact openExact_le onEnd_abs eta_rest abs_sumRows sumRows_lin sumRows_factor log_third)

variable {rows : List Row} {row : Row} {b k : ℝ}

/-- The ages are scaled as the page has them: every finite end is within `1/2` of one age `c`. The page moves the ages by `c` as well. Here they stay, and the lines along which the log of the rate moves have the
slope `-c`, which is the same. -/
def GScaled (rows : List Row) (c : ℝ) : Prop :=
  ∀ row ∈ rows, |row.l - c| ≤ 1 / 2 ∧ |row.aliveAt - c| ≤ 1 / 2 ∧ (∀ q : ℝ, row.goneBy = q → |q - c| ≤ 1 / 2) ∧ ∀ r : ℝ, row.r = r → |r - c| ≤ 1 / 2

/-- The mean of the age over a stretch is within `1/2` of `c`, and the variance is at most `1/12`, at every shape. -/
lemma tilt_spread_le {p q c : ℝ} (hpq : p < q) (hp : |p - c| ≤ 1 / 2) (hq : |q - c| ≤ 1 / 2) (b : ℝ) :
    |-c + ageTilt p q b| ≤ 1 / 2 ∧ 0 ≤ ageSpread p q b ∧ ageSpread p q b ≤ 1 / 12 := by
  rw [abs_le] at hp hq
  have m : p ≤ ageTilt p q b ∧ ageTilt p q b ≤ q := by
    have hin : ∀ᵐ x ∂MeasureTheory.volume.restrict (Ioo p q), x ∈ Ioo p q := MeasureTheory.ae_restrict_mem measurableSet_Ioo
    refine tiltMean_mem aemeasurable_id (hin.mono fun x hx => hx.1.le) (hin.mono fun x hx => hx.2.le) (fun h0 => ?_) b
    rw [MeasureTheory.Measure.restrict_eq_zero, Real.volume_Ioo, ENNReal.ofReal_eq_zero] at h0
    linarith
  refine ⟨abs_le.mpr ⟨by linarith [m.1], by linarith [m.2]⟩, ?_, ?_⟩
  · rw [← (hasDeriv_ageTilt hpq b).deriv]
    exact (show Monotone (ageTilt p q) from fun x y => ageTilt_mono hpq).deriv_nonneg
  · have := (ageSpread_anti hpq (b := b) le_rfl).2
    have : (q - p) ^ 2 ≤ 1 := by
      have h1 : 0 ≤ q - p := by linarith
      have h2 : q - p ≤ 1 := by linarith
      nlinarith
    linarith

/-- Of one row: the bounds of its part of `ℓ_bb` and of `ℓ_bφ` along the line. -/
lemma g_row_moves {c : ℝ} (h : row.Legal) (hs : |row.l - c| ≤ 1 / 2 ∧ |row.aliveAt - c| ≤ 1 / 2 ∧ (∀ q : ℝ, row.goneBy = q → |q - c| ≤ 1 / 2) ∧ ∀ r : ℝ, row.r = r → |r - c| ≤ 1 / 2)
    (b : ℝ) (hk : 0 < k) :
    |row.gBends (-c) b k| ≤ 1 / 3 * (row.n * (k * ageSize row.l row.aliveAt b) + 2 * (row.n * (row.exact + onEnd (fun _ => 1) row.goneBy))) ∧
      |row.gRateMoves (-c) b k| ≤ 1 / 2 * (row.n * (k * ageSize row.l row.aliveAt b) + 2 * (row.n * (row.exact + onEnd (fun _ => 1) row.goneBy))) := by
  obtain ⟨hn, -, hla, hag, hlr, -⟩ := row.parts h
  obtain ⟨s₁, s₂, s₃, s₄⟩ := hs
  have alone := Row.alone_nonneg h
  have hex : 0 ≤ row.exact := by unfold Row.exact; split <;> norm_num
  set z₀ := k * ageSize row.l row.aliveAt b with hz₀'
  have hz₀ : 0 ≤ z₀ := mul_nonneg hk.le (ageSize_nonneg hla b)
  have before₂ : |z₀ * ((-c + ageTilt row.l row.aliveAt b) ^ 2 + ageSpread row.l row.aliveAt b)| ≤ 1 / 3 * z₀ ∧
      |z₀ * (-c + ageTilt row.l row.aliveAt b)| ≤ 1 / 2 * z₀ := by
    rcases hla.eq_or_lt with e | hlt
    · have : z₀ = 0 := by rw [hz₀', ← e, ageSize_self, mul_zero]
      rw [this]; simp
    · obtain ⟨m₁, m₂, m₃⟩ := tilt_spread_le hlt s₁ s₂ b
      have m₄ : (-c + ageTilt row.l row.aliveAt b) ^ 2 ≤ (1 / 2) ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) m₁ 2
      rw [abs_mul z₀, abs_mul z₀, abs_of_nonneg hz₀, abs_of_nonneg (by positivity : 0 ≤ (-c + ageTilt row.l row.aliveAt b) ^ 2 + ageSpread row.l row.aliveAt b)]
      constructor
      · have := mul_le_mul_of_nonneg_left (add_le_add m₄ m₃) hz₀
        linarith
      · have := mul_le_mul_of_nonneg_left m₁ hz₀
        linarith
  -- a stretch with an end
  have part : ∀ {p : ℝ} {q : ℝ}, p < q → |p - c| ≤ 1 / 2 → |q - c| ≤ 1 / 2 →
      |bendPart (k * ageSize p q b) (-c + ageTilt p q b) (ageSpread p q b)| ≤ 1 / 3 ∧
      |etaOf (k * ageSize p q b) * (1 - k * ageSize p q b - etaOf (k * ageSize p q b)) * (-c + ageTilt p q b)| ≤ 1 / 2 := by
    intro p q hpq hp' hq'
    have hz := mul_pos hk (ageSize_pos hpq b)
    obtain ⟨m₁, m₂, m₃⟩ := tilt_spread_le hpq hp' hq' b
    have m₄ : (-c + ageTilt p q b) ^ 2 ≤ (1 / 2) ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) m₁ 2
    have e₁ := etaOf_pos hz
    have e₂ := etaOf_lt_one hz
    have e₃ := eta_rest hz
    constructor
    · unfold bendPart
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul _ ((-c + ageTilt p q b) ^ 2), abs_mul, abs_of_pos e₁, abs_of_nonneg m₂, abs_of_nonneg (sq_nonneg (-c + ageTilt p q b))]
      have i₁ : etaOf (k * ageSize p q b) * ageSpread p q b ≤ 1 * (1 / 12) := mul_le_mul e₂.le m₃ m₂ zero_le_one
      have i₂ := mul_le_mul e₃ m₄ (sq_nonneg _) zero_le_one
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
  have tri : ∀ A B C : ℝ, |(-A + B - C)| ≤ |A| + |B| + |C| := fun A B C => by
    refine (abs_sub _ _).trans (add_le_add ((abs_add_le _ _).trans ?_) le_rfl); rw [abs_neg]
  constructor
  · rw [Row.gBends, abs_mul, abs_of_pos hn]
    have h₁ := (tri _ _ _).trans (add_le_add (add_le_add before₂.1 g₁) w₁)
    have := mul_le_mul_of_nonneg_left (h₁.trans (by linarith : _ ≤ 1 / 3 * z₀ + 1 / 3 * (2 * (row.exact + onEnd (fun _ => 1) row.goneBy)))) hn.le
    refine this.trans (le_of_eq ?_)
    ring
  · rw [Row.gRateMoves, abs_mul, abs_of_pos hn]
    have h₁ := (tri _ _ _).trans (add_le_add (add_le_add before₂.2 g₂) w₂)
    have := mul_le_mul_of_nonneg_left (h₁.trans (by linarith : _ ≤ 1 / 2 * z₀ + 1 / 2 * (2 * (row.exact + onEnd (fun _ => 1) row.goneBy)))) hn.le
    refine this.trans (le_of_eq ?_)
    ring

/-- `|ℓ_bb|` and `|ℓ_bφ|` along the line, from the hazards before what is known. -/
lemma g_moves_le {c : ℝ} (h : ∀ row ∈ rows, row.Legal) (hs : GScaled rows c) (b : ℝ) (hk : 0 < k) :
    |sumRows rows fun row => row.gBends (-c) b k| ≤ 1 / 3 * (k * gBefore rows b + 2 * allFound rows) ∧
      |sumRows rows fun row => row.gRateMoves (-c) b k| ≤ 1 / 2 * (k * gBefore rows b + 2 * allFound rows) := by
  have h₁ := abs_sumRows rows _ _ fun row hr => (g_row_moves (h row hr) (hs row hr) b hk).1
  have h₂ := abs_sumRows rows _ _ fun row hr => (g_row_moves (h row hr) (hs row hr) b hk).2
  rw [sumRows_lin rows (fun row => row.n * (k * ageSize row.l row.aliveAt b)) (fun row => row.n * (row.exact + onEnd (fun _ => 1) row.goneBy)),
    sumRows_factor rows (fun row => ageSize row.l row.aliveAt b) k] at h₁ h₂
  exact ⟨h₁, h₂⟩

/-- Along the line the hazards before what is known grow by a factor of at most `36/31` over a way of `1 / 3.6`. -/
lemma g_before_grows {c : ℝ} (h : ∀ row ∈ rows, row.Legal) (hs : GScaled rows c) {b m c₀ : ℝ} (hbm : |b - m| * (1 / 2) ≤ 5 / 36) :
    lineK c₀ (-c) m b * gBefore rows b ≤ 36 / 31 * (exp c₀ * gBefore rows m) := by
  rw [gBefore, gBefore, ← sumRows_factor rows (fun row => ageSize row.l row.aliveAt b), ← sumRows_factor rows (fun row => ageSize row.l row.aliveAt m),
    ← sumRows_factor rows (fun row => exp c₀ * ageSize row.l row.aliveAt m)]
  refine sumRows_le fun row hr => ?_
  obtain ⟨hn, -, hla, -⟩ := row.parts (h row hr)
  obtain ⟨s₁, s₂, -⟩ := hs row hr
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  rcases hla.eq_or_lt with e | hlt
  · rw [← e]; simp [ageSize_self]
  have hzb := mul_pos (lineK_pos c₀ (-c) m b) (ageSize_pos hlt b)
  have hzm := mul_pos (exp_pos c₀) (ageSize_pos hlt m)
  obtain ⟨x, -, hlog⟩ := log_age_from_middle (lo := min b m) (hi := max b m) (m := m) (c₀ := c₀) (c₁ := -c) hlt
    ⟨min_le_right _ _, le_max_right _ _⟩ (b := b) ⟨min_le_left _ _, le_max_left _ _⟩
  have hmean := (tilt_spread_le hlt s₁ s₂ x).1
  have h₁ : (b - m) * (-c + ageTilt row.l row.aliveAt x) ≤ 5 / 36 := by
    refine (le_abs_self _).trans ?_
    rw [abs_mul]
    exact (mul_le_mul_of_nonneg_left hmean (abs_nonneg _)).trans hbm
  have h₂ : exp (5 / 36) ≤ 36 / 31 := by
    have := add_one_le_exp (-(5 / 36 : ℝ))
    rw [exp_neg] at this
    have h₃ : (31 / 36 : ℝ) ≤ (exp (5 / 36))⁻¹ := by linarith
    have := inv_anti₀ (by norm_num) h₃
    rw [inv_inv] at this
    linarith
  calc lineK c₀ (-c) m b * ageSize row.l row.aliveAt b = exp (log (lineK c₀ (-c) m b * ageSize row.l row.aliveAt b)) := (exp_log hzb).symm
    _ ≤ exp (log (exp c₀ * ageSize row.l row.aliveAt m) + 5 / 36) := exp_le_exp.mpr (by linarith)
    _ = exp c₀ * ageSize row.l row.aliveAt m * exp (5 / 36) := by rw [exp_add, exp_log hzm]
    _ ≤ exp c₀ * ageSize row.l row.aliveAt m * (36 / 31) := by gcongr
    _ = _ := mul_comm _ _

/-! ## What a better rate adds -/

/-- Minus the second slope in `x` is at least `N_X / x ^ 2` at every rate. -/
lemma g_bends_exact (h : ∀ row ∈ rows, row.Legal) (b : ℝ) (hk : 0 < k) : openExact rows ≤ sumRows rows fun row => row.gBendsInRate b k := by
  refine sumRows_le fun row hr => ?_
  obtain ⟨-, -, -, -, -, hkind⟩ := row.parts (h row hr)
  have nn := Row.gBendsInRate_nonneg (h row hr) b hk
  split_ifs with hr'
  · rcases hkind with ⟨h₁, h₂, -⟩ | ⟨h₁, -⟩
    · simp [Row.gBendsInRate, h₁, h₂, hr', onEnd]
    · rw [h₁, mul_zero]; exact nn
  · exact nn

/-- No rate gives more than `1.291 S ^ 2 / N_X` over the line, for a slope `S` there of at most `0.44 N_X` in size. -/
lemma g_gain_exact (h : ∀ row ∈ rows, row.Legal) (hk : 0 < k) (hX : 0 < openExact rows)
    (hS : |sumRows rows fun row => row.gRate b k| ≤ 49 / 111 * openExact rows) {x : ℝ} (hx : 0 < x) :
    (sumRows rows fun row => row.gValue b (x * k)) ≤ (sumRows rows fun row => row.gValue b k) +
      1291 / 1000 * (sumRows rows fun row => row.gRate b k) ^ 2 / openExact rows := by
  set N := openExact rows
  set S := sumRows rows fun row => row.gRate b k
  have d₁ : ∀ x, 0 < x → HasDerivAt (fun x => sumRows rows fun row => row.gValue b (x * k)) (sumRows rows fun row => row.gRate b (x * k) / x) x :=
    fun x hx => hasDeriv_sumRows (F := fun row x => row.gValue b (x * k)) (F' := fun row x => row.gRate b (x * k) / x)
      fun row hr => (Row.hasDeriv_gRateIn (h row hr) hk hx).1
  have d₂ : ∀ x, 0 < x → HasDerivAt (fun x => sumRows rows fun row => row.gRate b (x * k) / x)
      (sumRows rows fun row => -(row.gBendsInRate b (x * k) / x ^ 2)) x :=
    fun x hx => hasDeriv_sumRows (F := fun row x => row.gRate b (x * k) / x) (F' := fun row x => -(row.gBendsInRate b (x * k) / x ^ 2))
      fun row hr => (Row.hasDeriv_gRateIn (h row hr) hk hx).2
  have line := below_parabola (convex_Ioi 0) (mem_Ioi.mpr one_pos) (mem_Ioi.mpr hx) (K := 0)
    (G := fun x => (sumRows rows fun row => row.gValue b (x * k)) - N * log x)
    (G' := fun x => (sumRows rows fun row => row.gRate b (x * k) / x) - N * x⁻¹)
    (fun x hx => (d₁ x hx).sub ((hasDerivAt_log (ne_of_gt hx)).const_mul N))
    (fun x hx => (d₂ x hx).sub ((hasDerivAt_inv (ne_of_gt hx)).const_mul N))
    (fun x hx => by
      have hx' : 0 < x := hx
      have h₁ := g_bends_exact h b (mul_pos hx' hk)
      have h₂ : (sumRows rows fun row => -(row.gBendsInRate b (x * k) / x ^ 2)) = -((sumRows rows fun row => row.gBendsInRate b (x * k)) / x ^ 2) := by
        rw [sumRows_neg]; congr 1; simp only [sumRows, div_eq_mul_inv]; rw [List.sum_map_mul_right]
      rw [h₂]
      have h₃ : N / x ^ 2 ≤ (sumRows rows fun row => row.gBendsInRate b (x * k)) / x ^ 2 := by gcongr
      have h₄ : N * -(x ^ 2)⁻¹ = -(N / x ^ 2) := by ring
      rw [h₄]; linarith)
  simp only [one_mul, log_one, mul_zero, sub_zero, inv_one, mul_one, div_one, zero_mul, zero_div, add_zero] at line
  -- the highest of what is left
  set u := S / N
  have hSu : S = u * N := by rw [div_mul_cancel₀ _ hX.ne']
  have hu : |u| ≤ 49 / 111 := by rw [abs_div, abs_of_pos hX, div_le_iff₀ hX]; exact hS
  have hu1 : 0 < 1 - u := by linarith [(abs_le.mp hu).2]
  have hlog := log_le_sub_one_of_pos (mul_pos hu1 hx)
  rw [log_mul hu1.ne' hx.ne'] at hlog
  have h₅ := log_third hu
  have h₆ : N * (log x - (1 - u) * (x - 1)) ≤ N * (1291 / 1000 * u ^ 2) := mul_le_mul_of_nonneg_left (by linarith) hX.le
  have h₇ : 1291 / 1000 * S ^ 2 / N = N * (1291 / 1000 * u ^ 2) := by rw [hSu]; field_simp
  rw [h₇]
  have h₈ : (S - N) * (x - 1) = -(N * ((1 - u) * (x - 1))) := by rw [hSu]; ring
  change _ ≤ (sumRows rows fun row => row.gValue b k) + (S - N) * (x - 1) at line
  rw [h₈] at line
  linarith

/-! ## Lemma 2 -/

/-- The slope of the log-likelihood along a line from a rate at which the slope in it is 0 is the slope in the shape. -/
lemma slope_along (h : ∀ row ∈ rows, row.Legal) {m c₀ φ : ℝ} (flat : inRate (gTwo rows) (m, exp c₀) = 0) :
    inShape (gTwo rows) (m, exp c₀) = sumRows rows fun row => row.gAlong φ m (exp c₀) := by
  have hl : lineK c₀ φ m m = exp c₀ := by simp [lineK]
  have hz : (m, exp c₀) ∈ gDomain rows := mem_gDomain (exp_pos _)
  have d₀ := ((((gTwo_smooth h).of_le one_le_two).differentiableOn one_ne_zero).differentiableAt ((isOpen_gDomain rows).mem_nhds hz)).hasFDerivAt
  have d₁ : HasDerivAt (fun b => gTwo rows (b, lineK c₀ φ m b)) (fderiv ℝ (gTwo rows) (m, exp c₀) (1, exp c₀ * φ)) m := by
    have e := hasDeriv_lineK c₀ φ m m
    rw [hl] at e
    rw [← hl] at d₀
    have := HasFDerivAt.comp_hasDerivAt m d₀ ((hasDerivAt_id m).prodMk e)
    rwa [hl] at this
  have d₂ : HasDerivAt (fun b => gTwo rows (b, lineK c₀ φ m b)) (sumRows rows fun row => row.gAlong φ m (exp c₀)) m := by
    have := hasDeriv_sumRows (F := fun row b => row.gValue b (lineK c₀ φ m b)) (F' := fun row b => row.gAlong φ b (lineK c₀ φ m b)) (b := m) fun row hr =>
      Row.hasDeriv_gValue (h row hr) (hasDeriv_lineK c₀ φ m m) (lineK_pos _ _ _ _)
    rw [hl] at this
    refine this.congr_of_eventuallyEq (Eventually.of_forall fun b => ?_)
    change gTwo rows (b, lineK c₀ φ m b) = _
    rw [← gTwo_eq h b (lineK_pos _ _ _ _), gompLogLik_eq h b (lineK_pos _ _ _ _)]
  rw [← d₁.unique d₂, show ((1:ℝ), exp c₀ * φ) = (1, 0) + (exp c₀ * φ) • ((0:ℝ), (1:ℝ)) by simp, map_add, map_smul]
  have : fderiv ℝ (gTwo rows) (m, exp c₀) (0, 1) = 0 := flat
  rw [this, smul_zero, add_zero]; rfl

/-! ## Lemma 1 (c) -/

/-- **Lemma 1 (c)** of solved_gompertz.rst: with `N_X > 0` exact failures in windows without an end, and every finite end within `1/2` of one age, Lemma 1 (b) holds with `h₀ = N_X / (3.6 N_F)` and
`C = N_F (2.4 + 6.5 N_F / N_X)` on the whole line: at each shape `m` there is a best rate `k > 0`, and for all `b` within `h₀` of `m` the highest value is within `C (b - m) ^ 2 / 2` of the tangent with the slope there. -/
theorem gomp_numbers_near_tangent {c : ℝ} (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (hs : GScaled rows c) (hX : 0 < openExact rows) (m : ℝ) :
    ∃ k, 0 < k ∧ gHighest rows m = gTwo rows (m, k) ∧ inRate (gTwo rows) (m, k) = 0 ∧ ∀ b, |b - m| ≤ openExact rows / (3.6 * allFound rows) →
      |gHighest rows b - (gHighest rows m + inShape (gTwo rows) (m, k) * (b - m))| ≤
        allFound rows * (2.4 + 6.5 * (allFound rows / openExact rows)) / 2 * (b - m) ^ 2 := by
  set X := openExact rows
  set F := allFound rows
  obtain ⟨hXO, hXF⟩ := openExact_le h
  have hF : 0 < F := hX.trans_le hXF
  -- the best rate at `m`
  obtain ⟨lo, hi, hdom, hlo, hbest⟩ := gomp_rate_between h hD (b₀ := m) (B := m)
  obtain ⟨k, hk, -, top, hhigh⟩ := hbest m ⟨le_rfl, le_rfl⟩
  have hk0 : 0 < k := (hdom (show (m, k) ∈ Icc m m ×ˢ Icc lo hi from ⟨⟨le_rfl, le_rfl⟩, hk⟩)).resolve_left (hX.trans_le hXO).ne'
  have flat' : inRate (gTwo rows) (m, k) = 0 := by
    have hmax : IsLocalMax (fun k => gTwo rows (m, k)) k := by
      filter_upwards [Ioi_mem_nhds hk0] with x hx using top x hx
    exact hmax.hasDerivAt_eq_zero (gTwo_deriv h (mem_gDomain hk0)).1
  have flat : (sumRows rows fun row => row.gRate m k) = 0 := by rw [← gRate_rows h m hk0, flat', zero_mul]
  have hZ : k * gBefore rows m ≤ F := by
    have := gSlope_le h m hk0
    rw [flat', zero_mul] at this
    linarith
  have value : ∀ b x, 0 < x → gTwo rows (b, x) = sumRows rows fun row => row.gValue b x := fun b x hx => by
    rw [← gTwo_eq h b hx, gompLogLik_eq h b hx]
  refine ⟨k, hk0, hhigh, flat', fun b hbm => ?_⟩
  have hbmσ : |b - m| * F ≤ 5 / 18 * X := by
    rw [le_div_iff₀ (by positivity)] at hbm
    linarith
  have hbmσ' : |b - m| * (1 / 2) ≤ 5 / 36 := by
    have : |b - m| * F ≤ 5 / 18 * F := hbmσ.trans (by linarith)
    linarith [le_of_mul_le_mul_right this hF]
  -- the line on which the rate moves with the age `c`
  obtain ⟨c₀, rfl⟩ : ∃ c₀, exp c₀ = k := ⟨log k, exp_log hk0⟩
  have hl : lineK c₀ (-c) m m = exp c₀ := by simp [lineK]
  have near : ∀ x ∈ Icc (min b m) (max b m), |x - m| ≤ |b - m| := by
    intro x hx
    rcases le_total b m with h' | h'
    · rw [min_eq_left h', max_eq_right h'] at hx
      rw [abs_of_nonpos (by linarith [hx.2]), abs_of_nonpos (by linarith)]; linarith [hx.1]
    · rw [min_eq_right h', max_eq_left h'] at hx
      rw [abs_of_nonneg (by linarith [hx.1]), abs_of_nonneg (by linarith)]; linarith [hx.2]
  have bounds : ∀ x ∈ Icc (min b m) (max b m), |sumRows rows fun row => row.gBends (-c) x (lineK c₀ (-c) m x)| ≤ 98 / 93 * F ∧
      |sumRows rows fun row => row.gRateMoves (-c) x (lineK c₀ (-c) m x)| ≤ 49 / 31 * F := by
    intro x hx
    have g₁ := g_before_grows (c₀ := c₀) h hs ((mul_le_mul_of_nonneg_right (near x hx) (by norm_num)).trans hbmσ')
    obtain ⟨h₁, h₂⟩ := g_moves_le h hs x (lineK_pos c₀ (-c) m x)
    exact ⟨by linarith, by linarith⟩
  have hmI : m ∈ Icc (min b m) (max b m) := ⟨min_le_right _ _, le_max_right _ _⟩
  have hbI : b ∈ Icc (min b m) (max b m) := ⟨min_le_left _ _, le_max_left _ _⟩
  have d₁ : ∀ x ∈ Icc (min b m) (max b m), HasDerivAt (fun x => sumRows rows fun row => row.gValue x (lineK c₀ (-c) m x)) (sumRows rows fun row => row.gAlong (-c) x (lineK c₀ (-c) m x)) x :=
    fun x _ => hasDeriv_sumRows (F := fun row x => row.gValue x (lineK c₀ (-c) m x)) (F' := fun row x => row.gAlong (-c) x (lineK c₀ (-c) m x))
      fun row hr => Row.hasDeriv_gValue (h row hr) (hasDeriv_lineK c₀ (-c) m x) (lineK_pos _ _ _ _)
  have d₂ : ∀ x ∈ Icc (min b m) (max b m), HasDerivAt (fun x => sumRows rows fun row => row.gAlong (-c) x (lineK c₀ (-c) m x)) (sumRows rows fun row => row.gBends (-c) x (lineK c₀ (-c) m x)) x :=
    fun x _ => hasDeriv_sumRows (F := fun row x => row.gAlong (-c) x (lineK c₀ (-c) m x)) (F' := fun row x => row.gBends (-c) x (lineK c₀ (-c) m x))
      fun row hr => Row.hasDeriv_gAlong (h row hr) (hasDeriv_lineK c₀ (-c) m x) (lineK_pos _ _ _ _)
  have d₃ : ∀ x ∈ Icc (min b m) (max b m), HasDerivAt (fun x => sumRows rows fun row => row.gRate x (lineK c₀ (-c) m x)) (sumRows rows fun row => row.gRateMoves (-c) x (lineK c₀ (-c) m x)) x :=
    fun x _ => hasDeriv_sumRows (F := fun row x => row.gRate x (lineK c₀ (-c) m x)) (F' := fun row x => row.gRateMoves (-c) x (lineK c₀ (-c) m x))
      fun row hr => Row.hasDeriv_gRate (h row hr) (hasDeriv_lineK c₀ (-c) m x) (lineK_pos _ _ _ _)
  have slope := slope_along h (φ := -c) flat'
  have up := below_parabola (convex_Icc _ _) hmI hbI d₁ d₂ (fun x hx => (abs_le.mp (bounds x hx).1).2)
  have down := below_parabola (convex_Icc _ _) hmI hbI (fun x hx => (d₁ x hx).neg) (fun x hx => (d₂ x hx).neg) (K := 98 / 93 * F)
    (fun x hx => by linarith [(abs_le.mp (bounds x hx).1).1])
  simp only [Pi.neg_apply] at down
  rw [hl] at up down
  have hkb := lineK_pos c₀ (-c) m b
  have hS : |sumRows rows fun row => row.gRate b (lineK c₀ (-c) m b)| ≤ 49 / 31 * F * |b - m| := by
    have := moves_by d₃ (fun x hx => (bounds x hx).2) hmI hbI
    rwa [hl, flat, sub_zero] at this
  -- what a better rate adds
  have gain : ∀ x, 0 < x → gTwo rows (b, x) ≤ (sumRows rows fun row => row.gValue b (lineK c₀ (-c) m b)) + 1291 / 1000 * (49 / 31 * F * |b - m|) ^ 2 / X := by
    intro x hx
    have g := g_gain_exact h hkb hX (hS.trans (by linarith)) (div_pos hx hkb)
    rw [div_mul_cancel₀ _ hkb.ne'] at g
    rw [value b x hx]
    refine g.trans (add_le_add le_rfl ?_)
    have : (sumRows rows fun row => row.gRate b (lineK c₀ (-c) m b)) ^ 2 ≤ (49 / 31 * F * |b - m|) ^ 2 := by
      rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hS 2
    gcongr
  obtain ⟨lo', hi', hdom', -, hbest'⟩ := gomp_rate_between h hD (b₀ := b) (B := b)
  obtain ⟨t, ht, -, top', hhigh'⟩ := hbest' b ⟨le_rfl, le_rfl⟩
  have ht0 : 0 < t := (hdom' (show (b, t) ∈ Icc b b ×ˢ Icc lo' hi' from ⟨⟨le_rfl, le_rfl⟩, ht⟩)).resolve_left (hX.trans_le hXO).ne'
  have upper := gain t ht0
  have lower := top' _ hkb
  rw [value b _ hkb] at lower
  have e : 1291 / 1000 * (49 / 31 * F * |b - m|) ^ 2 / X = 1291 / 1000 * (49 / 31) ^ 2 * (F * (F / X)) * (b - m) ^ 2 := by
    rw [mul_pow, sq_abs]; field_simp
  rw [e] at upper
  have hsq := sq_nonneg (b - m)
  have hA : 0 ≤ F * (b - m) ^ 2 := by positivity
  have hB : 0 ≤ F * (F / X) * (b - m) ^ 2 := by positivity
  rw [hhigh, hhigh', slope, value m _ hk0, abs_le]
  constructor
  · nlinarith
  · nlinarith

end Surpyval.SolvedGompertzNumbers

#print axioms Surpyval.SolvedGompertzNumbers.gomp_numbers_near_tangent
