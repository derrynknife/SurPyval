import SurpyvalProofs.SolvedManyPeaksRate

/-!
# The ceiling at a rate of 0

Lemma 3 of `docs/proofs/solved_many_peaks.rst`, for the rows of a Weibull of which no unit is known to have failed in a window
without an end (`openFound rows = 0`, the page's `N_O = 0`).

* `limit_at_zero`, `limit_formula`: what the likelihood tends to as the rate goes to 0 at a held shape: the chances of the law in
  the windows whose density in the log age `y` is as `e^(b y)`. `limit_not_above`: (a).
* `rate_zero_ceiling`: (b). `slope_at_zero`: the slope at a rate of 0.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksZero

open SolvedManyPeaksRows SolvedManyPeaksBend SolvedManyPeaksBest SolvedManyPeaksCeiling SolvedManyPeaksRate

variable {rows : List Row} {row : Row} {b k : ℝ}

lemma each_closed (h : ∀ row ∈ rows, row.Legal) (h0 : SolvedManyPeaksRows.openFound rows = 0) : ∀ row ∈ rows, Row.openFound row = 0 := by
  intro r hr
  have nn : ∀ r ∈ rows, 0 ≤ Row.openFound r := fun r hr => mul_nonneg (r.parts (h r hr)).1.le (Row.alone_nonneg (h r hr))
  refine le_antisymm ?_ (nn r hr)
  rw [← h0]
  refine List.single_le_sum ?_ _ (List.mem_map.mpr ⟨r, hr, rfl⟩)
  intro x hx
  obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hx
  exact nn r hr

/-- **Lemma 3 (a)**, the limit: at a held shape the log-likelihood tends to `inTwo rows (b, 0)` as the scale grows. -/
theorem limit_at_zero (h : ∀ row ∈ rows, row.Legal) (h0 : SolvedManyPeaksRows.openFound rows = 0) (hb : 0 < b) :
    Tendsto (fun alpha => logLik rows alpha b) atTop (𝓝 (inTwo rows (b, 0))) := by
  have hc : ContinuousAt (fun k => inTwo rows (b, k)) 0 := (inTwo_deriv h ⟨hb, Or.inl h0⟩).1.continuousAt
  have hk : Tendsto (fun alpha : ℝ => b * alpha ^ (-b)) atTop (𝓝 0) := by
    simpa using (tendsto_rpow_neg_atTop hb).const_mul b
  refine (hc.tendsto.comp hk).congr' ?_
  filter_upwards [eventually_gt_atTop 0] with alpha ha
  have e := inTwo_eq h hb (mul_pos hb (rpow_pos_of_pos ha (-b)))
  rw [mul_div_cancel_left₀ _ hb.ne', scaleAt_rate ha hb] at e
  exact e.symm

/-- That limit, from the rows: with `hazSize p q b` the integral of `e^(b y)` over a stretch of the log age, a range adds the log
of its share of its window, and a failure at a known age `x` that of `x^b / x` over its window. -/
theorem limit_formula (h0 : SolvedManyPeaksRows.openFound rows = 0) :
    inTwo rows (b, 0) = sumRows rows fun row => row.n * (row.exact * (b * log row.aliveAt - log row.aliveAt) +
      onEnd (fun q => log (hazSize row.aliveAt q b)) row.goneBy - onEnd (fun r => log (hazSize row.l r b)) row.r) := by
  rw [inTwo, h0, zero_mul, zero_add, smoothPart]
  refine sumRows_congr fun row _ => ?_
  simp [Row.smoothPart, logShare_zero]

/-- **Lemma 3 (a)** of solved_many_peaks.rst: the value at a rate of 0 is not above the best limit `V`, a number that no limit of the
log-likelihood is above as the parameters run off. -/
theorem limit_not_above (h : ∀ row ∈ rows, row.Legal) (h0 : SolvedManyPeaksRows.openFound rows = 0) {V : ℝ}
    (hV : ∀ b c, 0 < b → Tendsto (fun alpha => logLik rows alpha b) atTop (𝓝 c) → c ≤ V) (hb : 0 < b) : inTwo rows (b, 0) ≤ V :=
  hV b _ hb (limit_at_zero h h0 hb)

/-! ## The second slope between the rates 0 and `K` -/

lemma shareBend_nonneg {z : ℝ} (hz : 0 ≤ z) : 0 ≤ shareBend z := by
  rcases hz.eq_or_lt with rfl | hz
  · exact shareBend_zero_pos.le
  · rw [shareBend_eq hz]; exact div_nonneg (chiOf_nonneg hz) (by positivity)

lemma shareBend_le {z : ℝ} (hz : 0 ≤ z) : shareBend z ≤ 1 / 12 := by
  have pos : ∀ z, 0 < z → shareBend z ≤ 1 / 12 := fun z hz => by
    rw [shareBend_eq hz, div_le_iff₀ (by positivity)]
    linarith [chiOf_le hz]
  rcases hz.eq_or_lt with rfl | hz
  · refine le_of_tendsto (shareBend_continuous.continuousWithinAt (s := Ioi 0)) ?_
    filter_upwards [self_mem_nhdsWithin] with z hz using pos z hz
  · exact pos z hz

lemma shareBend_anti {v w : ℝ} (hv : 0 ≤ v) (h : v ≤ w) : shareBend w ≤ shareBend v := by
  have pos : ∀ v, 0 < v → v ≤ w → shareBend w ≤ shareBend v := fun v hv h => by
    rw [shareBend_eq hv, shareBend_eq (hv.trans_le h)]; exact chiSq_anti hv h
  rcases hv.eq_or_lt with rfl | hv
  · rcases h.eq_or_lt with rfl | hw
    · exact le_rfl
    · refine ge_of_tendsto (shareBend_continuous.continuousWithinAt (s := Ioi 0)) ?_
      filter_upwards [Ioc_mem_nhdsGT hw] with z hz using pos z hz.1 hz.2
  · exact pos v hv h

/-- `z ^ 2 shareBend (k z)` rises in `z`: it is `χ(k z) / k ^ 2`. -/
lemma sq_shareBend_mono {k u v : ℝ} (hk : 0 ≤ k) (hu : 0 < u) (huv : u ≤ v) : u ^ 2 * shareBend (k * u) ≤ v ^ 2 * shareBend (k * v) := by
  have hv := hu.trans_le huv
  rcases hk.eq_or_lt with rfl | hk
  · simp only [zero_mul]
    exact mul_le_mul_of_nonneg_right (by gcongr) shareBend_zero_pos.le
  · have e : ∀ z, 0 < z → z ^ 2 * shareBend (k * z) = chiOf (k * z) / k ^ 2 := fun z hz => by
      rw [shareBend_eq (mul_pos hk hz)]; field_simp
    rw [e u hu, e v hv]
    exact div_le_div_of_nonneg_right (chiOf_mono (mul_pos hk hu) (by gcongr)) (by positivity)

/-- The page's `μ`: `E₂` is for each row at most the hazard of its window over the rate, and `E₁` at least that of its range. -/
noncomputable def zeroBend (rows : List Row) (K : ℝ) (E₁ E₂ : Row → ℝ) : ℝ :=
  1 / K ^ 2 * (sumRows rows fun row => onEnd (fun _ => row.n * chiOf (K * E₂ row)) row.r) -
    1 / 12 * sumRows rows fun row => onEnd (fun _ => row.n * E₁ row ^ 2) row.goneBy

lemma sums_two (F G : Row → ℝ) (a c : ℝ) :
    a * sumRows rows F - c * sumRows rows G = sumRows rows fun row => a * F row - c * G row := by
  induction rows with
  | nil => simp [sumRows]
  | cons r rows ih =>
    simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢
    rw [← ih]; ring

lemma bend_least (h : ∀ row ∈ rows, row.Legal) (hb : 0 < b) {K : ℝ} (hK : 0 < K) {E₁ E₂ : Row → ℝ}
    (h₁ : ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → hazSize row.aliveAt q b ≤ E₁ row)
    (h₂ : ∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < E₂ row ∧ E₂ row ≤ hazSize row.l r b) (hk : k ∈ Icc 0 K) :
    (sumRows rows fun row => Row.smoothBend row b k) ≤ -zeroBend rows K E₁ E₂ := by
  rw [zeroBend, sums_two, ← sumRows_neg]
  refine sumRows_le fun row hr => ?_
  obtain ⟨hn, hl, hla, hag, hlr, -⟩ := row.parts (h row hr)
  have part₁ : onEnd (fun q => hazSize row.aliveAt q b ^ 2 * shareBend (k * hazSize row.aliveAt q b)) row.goneBy ≤
      onEnd (fun _ => 1 / 12 * E₁ row ^ 2) row.goneBy := onEnd_mono fun q hq => by
    have hz := hazSize_pos (hl.trans hla) (WithTop.coe_lt_coe.mp (hq ▸ hag)) hb
    have i₁ := shareBend_le (mul_nonneg hk.1 hz.le)
    have i₂ : hazSize row.aliveAt q b ^ 2 ≤ E₁ row ^ 2 := pow_le_pow_left₀ hz.le (h₁ row hr q hq) 2
    calc _ ≤ hazSize row.aliveAt q b ^ 2 * (1 / 12) := by gcongr
      _ ≤ E₁ row ^ 2 * (1 / 12) := by gcongr
      _ = _ := by ring
  have part₂ : onEnd (fun _ => 1 / K ^ 2 * chiOf (K * E₂ row)) row.r ≤
      onEnd (fun r => hazSize row.l r b ^ 2 * shareBend (k * hazSize row.l r b)) row.r := onEnd_mono fun r hr' => by
    have hz := hazSize_pos hl (WithTop.coe_lt_coe.mp (hr' ▸ hlr)) hb
    obtain ⟨i₁, i₂⟩ := h₂ row hr r hr'
    calc 1 / K ^ 2 * chiOf (K * E₂ row) ≤ 1 / K ^ 2 * chiOf (K * hazSize row.l r b) := by
          have := chiOf_mono (mul_pos hK i₁) (mul_le_mul_of_nonneg_left i₂ hK.le)
          gcongr
      _ = hazSize row.l r b ^ 2 * shareBend (K * hazSize row.l r b) := by rw [shareBend_eq (mul_pos hK hz)]; field_simp
      _ ≤ _ := by
        have := shareBend_anti (mul_nonneg hk.1 hz.le) (mul_le_mul_of_nonneg_right hk.2 hz.le)
        gcongr
  have e : ∀ (c a : ℝ) (q : WithTop ℝ), onEnd (fun _ => c * a) q = c * onEnd (fun _ => a) q := fun c a q => by
    induction q with
    | top => simp [onEnd]
    | coe q => rfl
  rw [e] at part₁ part₂
  rw [Row.smoothBend, e, e]
  have := mul_le_mul_of_nonneg_left (add_le_add part₁ (neg_le_neg part₂)) hn.le
  linarith

lemma bend_nonpos (h : ∀ row ∈ rows, row.Legal) (h0 : SolvedManyPeaksRows.openFound rows = 0) (hb : 0 < b) (hk : 0 ≤ k) :
    (sumRows rows fun row => Row.smoothBend row b k) ≤ 0 := by
  have hz : (0:ℝ) = sumRows rows fun _ => 0 := by simp [sumRows]
  rw [hz]
  refine sumRows_le fun row hr => ?_
  obtain ⟨hn, hl, hla, hag, hlr, hkind⟩ := row.parts (h row hr)
  have ho := (mul_eq_zero.mp (each_closed h h0 row hr)).resolve_left hn.ne'
  refine mul_nonpos_of_nonneg_of_nonpos hn.le (sub_nonpos.mpr ?_)
  have nn : 0 ≤ onEnd (fun r => hazSize row.l r b ^ 2 * shareBend (k * hazSize row.l r b)) row.r := onEnd_nonneg fun r hr' => by
    have hz := hazSize_pos hl (WithTop.coe_lt_coe.mp (hr' ▸ hlr)) hb
    have := shareBend_nonneg (mul_nonneg hk hz.le)
    positivity
  rcases eq_or_ne row.goneBy ⊤ with hg | hg
  · rw [hg]; exact nn
  · obtain ⟨q, hq⟩ := WithTop.ne_top_iff_exists.mp hg
    rcases hkind with ⟨-, h₂, -⟩ | ⟨h₁, h₂⟩
    · exact absurd h₂ hg
    · rcases eq_or_ne row.r ⊤ with hr' | hr'
      · rw [h₁, ← hq, hr'] at ho; simp [onEnd] at ho
      · obtain ⟨r, hr'⟩ := WithTop.ne_top_iff_exists.mp hr'
        rw [← hq, ← hr'] at h₂
        rw [← hq] at hag
        have hqr := WithTop.coe_le_coe.mp h₂
        have haq := WithTop.coe_lt_coe.mp hag
        rw [← hq, ← hr']
        refine sq_shareBend_mono hk (hazSize_pos (hl.trans hla) haq hb) ?_
        have i₁ : row.l ^ b ≤ row.aliveAt ^ b := rpow_le_rpow hl hla hb.le
        have i₂ : q ^ b ≤ r ^ b := rpow_le_rpow ((hl.trans hla).trans haq.le) hqr hb.le
        unfold hazSize; gcongr

/-- **Lemma 3 (b)** of solved_many_peaks.rst: let the slope in the rate at 0 be at most `g`. If `g ≤ 0`, no value at this shape is above
that at the rate 0. If `0 < g ≤ K μ`, with `μ` the page's (`zeroBend`), none is above it by more than `g ^ 2 / (2 μ)`. -/
theorem rate_zero_ceiling (h : ∀ row ∈ rows, row.Legal) (h0 : SolvedManyPeaksRows.openFound rows = 0) (hb : 0 < b) {g : ℝ}
    (hg : (sumRows rows fun row => Row.smoothSlope row b 0) ≤ g) :
    (g ≤ 0 → highest rows b ≤ inTwo rows (b, 0)) ∧
    ∀ {K : ℝ} {E₁ E₂ : Row → ℝ}, 0 < K → (∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → hazSize row.aliveAt q b ≤ E₁ row) →
      (∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < E₂ row ∧ E₂ row ≤ hazSize row.l r b) → 0 < g → g ≤ K * zeroBend rows K E₁ E₂ →
      highest rows b ≤ inTwo rows (b, 0) + g ^ 2 / (2 * zeroBend rows K E₁ E₂) := by
  set G := fun k => inTwo rows (b, k)
  set G' := fun k => sumRows rows fun row => Row.smoothSlope row b k
  have d₁ : ∀ k, HasDerivAt G (G' k) k := by
    intro k
    have : G = fun k => sumRows rows fun row => Row.smoothPart row (b, k) := by
      funext k; simp [G, inTwo, h0, smoothPart]
    rw [this]
    exact sum_hasDeriv (F := fun row k => Row.smoothPart row (b, k)) rows fun row => hasDeriv_smooth row b k
  have d₂ : ∀ k, HasDerivAt G' (sumRows rows fun row => Row.smoothBend row b k) k := fun k =>
    sum_hasDeriv (F := fun row k => Row.smoothSlope row b k) rows fun row => hasDeriv_smoothSlope row b k
  have flat : ∀ x y, 0 ≤ x → x ≤ y → G y ≤ G x + G' x * (y - x) := by
    intro x y hx hxy
    have := below_parabola (convex_Icc x y) (left_mem_Icc.mpr hxy) (right_mem_Icc.mpr hxy) (fun z _ => d₁ z) (fun z _ => d₂ z)
      (K := 0) (fun z hz => bend_nonpos h h0 hb (hx.trans hz.1))
    linarith
  -- the highest value is no more than what holds for every rate above 0
  have sup : ∀ V, (∀ k, 0 < k → G k ≤ V) → highest rows b ≤ V := by
    intro V hV
    refine csSup_le ⟨_, 1, mem_Ioi.mpr one_pos, rfl⟩ ?_
    rintro _ ⟨alpha, ha, rfl⟩
    have hk : 0 < b * alpha ^ (-b) := mul_pos hb (rpow_pos_of_pos ha _)
    have e := inTwo_eq h hb hk
    rw [mul_div_cancel_left₀ _ hb.ne', scaleAt_rate ha hb] at e
    change logLik rows alpha b ≤ V
    rw [e]; exact hV _ hk
  refine ⟨fun hg0 => sup _ fun k hk => ?_, fun {K E₁ E₂} hK h₁ h₂ hg0 hgK => sup _ fun k hk => ?_⟩
  · have := flat 0 k le_rfl hk.le
    have h₃ : G' 0 * (k - 0) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (hg.trans hg0) (by linarith)
    linarith
  · set μ := zeroBend rows K E₁ E₂
    have hμ : 0 < μ := (mul_pos_iff_of_pos_left hK).mp (hg0.trans_le hgK)
    have near : ∀ k ∈ Icc 0 K, G k ≤ G 0 + g ^ 2 / (2 * μ) := by
      intro k hk
      have := below_parabola (convex_Icc 0 K) (left_mem_Icc.mpr hK.le) hk (fun z _ => d₁ z) (fun z _ => d₂ z)
        (K := -μ) (fun z hz => bend_least h hb hK h₁ h₂ hz)
      have h₃ := adds_little (s := g) (d := k) hμ
      have h₄ : G' 0 * (k - 0) ≤ g * k := by rw [sub_zero]; exact mul_le_mul_of_nonneg_right hg hk.1
      rw [sub_zero] at this h₄
      linarith
    rcases le_total k K with hkK | hkK
    · exact near k ⟨hk.le, hkK⟩
    · -- beyond `K` it falls
      have slope : G' K + μ * K ≤ G' 0 + μ * 0 :=
        falls_to (g := fun k => G' k + μ * k) hK.le
          (fun z _ => ((d₂ z).add ((hasDerivAt_id z).const_mul μ)).continuousAt.continuousWithinAt)
          (fun z _ => (d₂ z).add ((hasDerivAt_id z).const_mul μ))
          (fun z hz => by
            have := bend_least h hb hK h₁ h₂ (k := z) ⟨hz.1.le, hz.2.le⟩
            simp only [mul_one]; linarith)
      have h₃ := flat K k hK.le hkK
      have h₄ : G' K * (k - K) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)
      linarith [near K ⟨hK.le, le_rfl⟩]

/-! ## The slope at a rate of 0 -/

lemma shareSlope_zero : shareSlope 0 = -(1 / 2) := by
  have h₁ : Tendsto shareSlope (𝓝[>] 0) (𝓝 (shareSlope 0)) := shareSlope_smooth.continuous.continuousWithinAt
  have h₂ : Tendsto shareSlope (𝓝[>] 0) (𝓝 (-(1 / 2))) := by
    refine eta_near.neg.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with z hz
    have hz' : (0:ℝ) < z := hz
    have : HasDerivAt logShare (etaOf z / z - z⁻¹) z := by
      refine ((hasDeriv_logFail hz').sub (hasDerivAt_log hz'.ne')).congr_of_eventuallyEq ?_
      filter_upwards [Ioi_mem_nhds hz'] with v hv
      have := logShare_eq hv
      simp only [Pi.sub_apply]; linarith
    rw [shareSlope, this.deriv]; field_simp; ring
  exact tendsto_nhds_unique h₁ h₂

/-- **The slope at a rate of 0**, after Lemma 3 of solved_many_peaks.rst: half the sum, over the rows whose window ends, of what the window
holds after what is known less what it holds before; less, over the units still running in the others, what it holds before. -/
theorem slope_at_zero (h : ∀ row ∈ rows, row.Legal) (h0 : SolvedManyPeaksRows.openFound rows = 0) :
    (sumRows rows fun row => Row.smoothSlope row b 0) =
      sumRows rows fun row => if row.r = ⊤ then -(row.n * hazSize row.l row.aliveAt b) else
        1 / 2 * (row.n * (onEnd (fun r => onEnd (fun q => hazSize q r b) row.stop) row.r - hazSize row.l row.aliveAt b)) := by
  refine sumRows_congr fun row hr => ?_
  obtain ⟨hn, -, -, -, -, hkind⟩ := row.parts (h row hr)
  have ho := (mul_eq_zero.mp (each_closed h h0 row hr)).resolve_left hn.ne'
  have split : ∀ p q r : ℝ, hazSize p r b = hazSize p q b + hazSize q r b := fun p q r => by unfold hazSize; ring
  obtain ⟨seen, l, r, n⟩ := row
  simp only [Row.smoothSlope, zero_mul, shareSlope_zero]
  induction r with
  | top =>
    cases seen <;> simp [Row.exact, Row.goneBy, onEnd] at ho ⊢
  | coe r =>
    simp only [WithTop.coe_ne_top, ite_false]
    cases seen with
    | failedAt x => simp only [Row.goneBy, Row.aliveAt, Row.stop, onEnd]; rw [split l x r]; ring
    | running x =>
      simp only [Row.goneBy, Row.aliveAt, Row.stop, onEnd]
      rw [split l x r, show hazSize r r b = 0 by simp [hazSize]]; ring
    | failedBy x => simp only [Row.goneBy, Row.aliveAt, Row.stop, onEnd]; rw [split l x r, show hazSize l l b = 0 by simp [hazSize]]; ring
    | failedBetween a q => simp only [Row.goneBy, Row.aliveAt, Row.stop, onEnd]; rw [split l a r, split a q r]; ring

end Surpyval.SolvedManyPeaksZero

#print axioms Surpyval.SolvedManyPeaksZero.limit_at_zero
#print axioms Surpyval.SolvedManyPeaksZero.limit_formula
#print axioms Surpyval.SolvedManyPeaksZero.limit_not_above
#print axioms Surpyval.SolvedManyPeaksZero.rate_zero_ceiling
#print axioms Surpyval.SolvedManyPeaksZero.slope_at_zero
