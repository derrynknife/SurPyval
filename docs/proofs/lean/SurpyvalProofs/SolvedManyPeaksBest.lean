import SurpyvalProofs.SolvedManyPeaksRows
import SurpyvalProofs.MiddleRule

/-!
# The best rate at each shape lies between two numbers, and the likelihood bends down there

For Lemma 1 of `docs/proofs/solved_many_peaks.rst`: `inRate_bends_down`, minus the second slope in the rate is above 0, at a
rate of 0 as well, where no unit is known to have failed in a window without an end; `best_rate_between`, the best rates over
a closed stretch of shapes are between two numbers, the lower one above 0 if some unit is known so.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksBest

open SolvedManyPeaksRows SolvedManyPeaksBend

/-- What is known of the row starts after its window does, and at the age `s` (`p > l` on the page). -/
def Row.LateAt (s : ℝ) (row : Row) : Prop := row.start = s ∧ row.l < s

/-- What is known of the row ends before its window does, and at the age `e` (`q < r` on the page). -/
def Row.EarlyAt (e : ℝ) (row : Row) : Prop := row.stop = e ∧ (e : WithTop ℝ) < row.r

/-- **(D)** of the page: `s* > e*`, or `s* = e*` and no row is an exact failure. (That no exact failure is at the start of its
own window is in `Row.Legal`.) -/
def Apart (rows : List Row) : Prop :=
  ∃ s e : ℝ, (∃ row ∈ rows, Row.LateAt s row) ∧ (∃ row ∈ rows, Row.EarlyAt e row) ∧
    (e < s ∨ e = s ∧ ∀ row ∈ rows, row.exact = 0)

lemma start_eq (row : Row) : row.start = row.aliveAt := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> rfl

lemma early_curved {row : Row} {e : ℝ} (h : Row.EarlyAt e row) : row.Curved := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨h₁, h₂⟩ := h
  cases seen with
  | failedAt x => trivial
  | running x => simp only [Row.stop] at h₁; simp only [h₁, lt_self_iff_false] at h₂
  | failedBy x => simp only [Row.stop] at h₁; simp only [Row.Curved]; rwa [h₁]
  | failedBetween a b => simp only [Row.stop] at h₁; simp only [Row.Curved]; exact Or.inr (by rwa [h₁])

/-! ## The second slope of `logShare` -/

/-- The slope of `logShare`. -/
noncomputable def shareSlope (z : ℝ) : ℝ := deriv logShare z

/-- Its slope. -/
noncomputable def shareBend (z : ℝ) : ℝ := deriv shareSlope z

lemma hasDeriv_logShare (z : ℝ) : HasDerivAt logShare (shareSlope z) z :=
  ((logShare_smooth.differentiable two_ne_zero) z).hasDerivAt

lemma shareSlope_smooth : ContDiff ℝ 1 shareSlope := by
  have : ContDiff ℝ (1 + 1) logShare := by simpa [one_add_one_eq_two] using logShare_smooth
  exact (contDiff_succ_iff_deriv.mp this).2.2

lemma hasDeriv_shareSlope (z : ℝ) : HasDerivAt shareSlope (shareBend z) z :=
  ((shareSlope_smooth.differentiable one_ne_zero) z).hasDerivAt

lemma shareBend_continuous : Continuous shareBend := shareSlope_smooth.continuous_deriv le_rfl

lemma shareBend_eq {z : ℝ} (hz : 0 < z) : shareBend z = chiOf z / z ^ 2 := by
  have h₁ : ∀ w, 0 < w → HasDerivAt logShare (rateSlope 1 w - w⁻¹) w := by
    intro w hw
    have := (hasDeriv_logMass one_pos hw).sub (hasDerivAt_log hw.ne')
    refine this.congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds hw] with v hv
    have := logShare_eq hv
    simp only [Pi.sub_apply, one_mul]; linarith
  have h₂ : shareSlope =ᶠ[𝓝 z] fun w => rateSlope 1 w - w⁻¹ := by
    filter_upwards [Ioi_mem_nhds hz] with w hw using (h₁ w hw).deriv
  have h₃ := ((hasDeriv_rateSlope one_pos hz).sub (hasDerivAt_inv hz.ne')).congr_of_eventuallyEq h₂
  rw [shareBend, h₃.deriv, chiSq_eq hz]
  have hs : sinh (z / 2) ≠ 0 := (sinh_pos_iff.mpr (by linarith)).ne'
  field_simp
  ring

lemma shareBend_zero_pos : 0 < shareBend 0 := by
  have one : 0 < chiOf 1 := by
    have h := chiSq_eq one_pos
    have h₁ : (1:ℝ) / 2 < sinh (1 / 2) := self_lt_sinh_iff.mpr (by norm_num)
    have h₂ : 1 / sinh (1 / 2) ^ 2 < 1 / (1 / 2 : ℝ) ^ 2 := by gcongr
    rw [one_pow, div_one] at h
    rw [h]; linarith
  refine one.trans_le (ge_of_tendsto (shareBend_continuous.continuousWithinAt (s := Ioi 0)) ?_)
  filter_upwards [Ioc_mem_nhdsGT one_pos] with z hz
  rw [shareBend_eq hz.1]
  simpa using chiSq_anti hz.1 hz.2

/-! ## The slopes of the smooth part in the rate -/

/-- The slope of the smooth part of a row in `k`. -/
noncomputable def Row.smoothSlope (row : Row) (b k : ℝ) : ℝ :=
  row.n * (-hazSize row.l row.aliveAt b + onEnd (fun q => hazSize row.aliveAt q b * shareSlope (k * hazSize row.aliveAt q b)) row.goneBy -
    onEnd (fun r => hazSize row.l r b * shareSlope (k * hazSize row.l r b)) row.r)

/-- Its slope. -/
noncomputable def Row.smoothBend (row : Row) (b k : ℝ) : ℝ :=
  row.n * (onEnd (fun q => hazSize row.aliveAt q b ^ 2 * shareBend (k * hazSize row.aliveAt q b)) row.goneBy -
    onEnd (fun r => hazSize row.l r b ^ 2 * shareBend (k * hazSize row.l r b)) row.r)

lemma hasDeriv_at_end {F : ℝ → ℝ → ℝ} {F' : ℝ → ℝ} {k : ℝ} (q : WithTop ℝ) (h : ∀ x : ℝ, HasDerivAt (F x) (F' x) k) :
    HasDerivAt (fun k => onEnd (fun x => F x k) q) (onEnd F' q) k := by
  induction q with
  | top => exact hasDerivAt_const _ _
  | coe q => exact h q

lemma hasDeriv_smooth (row : Row) (b k : ℝ) : HasDerivAt (fun k => Row.smoothPart row (b, k)) (Row.smoothSlope row b k) k := by
  have part : ∀ p q : ℝ, HasDerivAt (fun k => log (hazSize p q b) + logShare (k * hazSize p q b))
      (hazSize p q b * shareSlope (k * hazSize p q b)) k := by
    intro p q
    have := ((hasDeriv_logShare (k * hazSize p q b)).comp k ((hasDerivAt_id k).mul_const (hazSize p q b))).const_add
      (log (hazSize p q b))
    refine this.congr_deriv ?_
    ring
  have first : HasDerivAt (fun k => row.exact * (b * log row.aliveAt - log row.aliveAt) - k * hazSize row.l row.aliveAt b)
      (-hazSize row.l row.aliveAt b) k := by
    have := ((hasDerivAt_id k).mul_const (hazSize row.l row.aliveAt b)).const_sub (row.exact * (b * log row.aliveAt - log row.aliveAt))
    refine this.congr_deriv ?_
    ring
  exact ((first.add (hasDeriv_at_end row.goneBy fun q => part row.aliveAt q)).sub (hasDeriv_at_end row.r fun r => part row.l r)).const_mul row.n

lemma hasDeriv_smoothSlope (row : Row) (b k : ℝ) : HasDerivAt (fun k => Row.smoothSlope row b k) (Row.smoothBend row b k) k := by
  have part : ∀ p q : ℝ, HasDerivAt (fun k => hazSize p q b * shareSlope (k * hazSize p q b))
      (hazSize p q b ^ 2 * shareBend (k * hazSize p q b)) k := by
    intro p q
    have := ((hasDeriv_shareSlope (k * hazSize p q b)).comp k ((hasDerivAt_id k).mul_const (hazSize p q b))).const_mul (hazSize p q b)
    refine this.congr_deriv ?_
    ring
  have := (((hasDerivAt_const k (-hazSize row.l row.aliveAt b)).add (hasDeriv_at_end row.goneBy fun q => part row.aliveAt q)).sub
    (hasDeriv_at_end row.r fun r => part row.l r)).const_mul row.n
  refine this.congr_deriv ?_
  simp only [Row.smoothBend]; ring

/-- At a rate of 0, a row that is not of a failure in a window without an end bends down or is level. -/
lemma bend_at_zero {row : Row} (h : row.Legal) (ho : Row.openFound row = 0) {b : ℝ} (hb : 0 < b) :
    Row.smoothBend row b 0 ≤ 0 ∧ ((∃ e, Row.EarlyAt e row) → Row.smoothBend row b 0 < 0) := by
  have hS := shareBend_zero_pos
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  have ho' := (mul_eq_zero.mp ho).resolve_left hn.ne'
  have haz : ∀ {p q u v : ℝ}, 0 ≤ p → p ≤ u → u < v → v ≤ q → 
      0 < hazSize u v b ∧ hazSize u v b ≤ hazSize p q b ∧ (v < q → hazSize u v b < hazSize p q b) := by
    intro p q u v hp hpu huv hvq
    have i₁ : p ^ b ≤ u ^ b := rpow_le_rpow hp hpu hb.le
    have i₂ : v ^ b ≤ q ^ b := rpow_le_rpow ((hp.trans hpu).trans huv.le) hvq hb.le
    have i₃ : v < q → v ^ b < q ^ b := fun h => rpow_lt_rpow ((hp.trans hpu).trans huv.le) h hb
    refine ⟨hazSize_pos (hp.trans hpu) huv hb, ?_, fun h => ?_⟩ <;> unfold hazSize
    · gcongr
    · exact div_lt_div_of_pos_right (by linarith [i₃ h]) hb
  cases seen with
  | failedAt x =>
    simp only [Row.exact, Row.goneBy] at ho'
    induction r with
    | top => simp [onEnd] at ho'
    | coe r =>
      have hz := hazSize_pos hl (lt_of_lt_of_le h.1 (WithTop.coe_le_coe.mp h.2)) hb
      have : Row.smoothBend ⟨.failedAt x, l, (r : WithTop ℝ), n⟩ b 0 = -(n * (hazSize l r b ^ 2 * shareBend 0)) := by
        simp [Row.smoothBend, Row.goneBy, onEnd]
      rw [this]
      have : 0 < n * (hazSize l r b ^ 2 * shareBend 0) := by positivity
      exact ⟨by linarith, fun _ => by linarith⟩
  | running x =>
    induction r with
    | top =>
      refine ⟨by simp [Row.smoothBend, Row.goneBy, onEnd], ?_⟩
      rintro ⟨e, h₁, h₂⟩
      simp [Row.stop] at h₁
    | coe r =>
      obtain ⟨i₁, i₂, -⟩ := haz hl h.1 (WithTop.coe_lt_coe.mp h.2) (le_refl r)
      have : Row.smoothBend ⟨.running x, l, (r : WithTop ℝ), n⟩ b 0 = n * ((hazSize x r b ^ 2 - hazSize l r b ^ 2) * shareBend 0) := by
        simp only [Row.smoothBend, Row.goneBy, Row.aliveAt, onEnd, zero_mul]; ring
      rw [this]
      refine ⟨mul_nonpos_of_nonneg_of_nonpos hn.le (mul_nonpos_of_nonpos_of_nonneg ?_ hS.le), ?_⟩
      · have := pow_le_pow_left₀ i₁.le i₂ 2; linarith
      · rintro ⟨e, h₁, h₂⟩
        simp only [Row.stop] at h₁
        simp only [h₁, lt_self_iff_false] at h₂
  | failedBy x =>
    simp only [Row.exact, Row.goneBy] at ho'
    induction r with
    | top => simp [onEnd] at ho'
    | coe r =>
      obtain ⟨i₁, i₂, i₃⟩ := haz hl le_rfl h.1 (WithTop.coe_le_coe.mp h.2)
      have : Row.smoothBend ⟨.failedBy x, l, (r : WithTop ℝ), n⟩ b 0 = n * ((hazSize l x b ^ 2 - hazSize l r b ^ 2) * shareBend 0) := by
        simp only [Row.smoothBend, Row.goneBy, Row.aliveAt, onEnd, zero_mul]; ring
      rw [this]
      refine ⟨mul_nonpos_of_nonneg_of_nonpos hn.le (mul_nonpos_of_nonpos_of_nonneg ?_ hS.le), ?_⟩
      · have := pow_le_pow_left₀ i₁.le i₂ 2; linarith
      · rintro ⟨e, h₁, h₂⟩
        simp only [Row.stop, WithTop.coe_inj] at h₁
        subst h₁
        have := pow_lt_pow_left₀ (i₃ (WithTop.coe_lt_coe.mp h₂)) i₁.le two_ne_zero
        exact mul_neg_of_pos_of_neg hn (mul_neg_of_neg_of_pos (by linarith) hS)
  | failedBetween a q =>
    simp only [Row.exact, Row.goneBy] at ho'
    induction r with
    | top => simp [onEnd] at ho'
    | coe r =>
      obtain ⟨i₁, i₂, i₃⟩ := haz hl h.1 h.2.1 (WithTop.coe_le_coe.mp h.2.2)
      have : Row.smoothBend ⟨.failedBetween a q, l, (r : WithTop ℝ), n⟩ b 0 = n * ((hazSize a q b ^ 2 - hazSize l r b ^ 2) * shareBend 0) := by
        simp only [Row.smoothBend, Row.goneBy, Row.aliveAt, onEnd, zero_mul]; ring
      rw [this]
      refine ⟨mul_nonpos_of_nonneg_of_nonpos hn.le (mul_nonpos_of_nonpos_of_nonneg ?_ hS.le), ?_⟩
      · have := pow_le_pow_left₀ i₁.le i₂ 2; linarith
      · rintro ⟨e, h₁, h₂⟩
        simp only [Row.stop, WithTop.coe_inj] at h₁
        subst h₁
        have := pow_lt_pow_left₀ (i₃ (WithTop.coe_lt_coe.mp h₂)) i₁.le two_ne_zero
        exact mul_neg_of_pos_of_neg hn (mul_neg_of_neg_of_pos (by linarith) hS)

/-! ## The log-likelihood of the sample in the shape and the rate -/

/-- The log-likelihood in the shape `b` and the factor `k` of the hazard. -/
noncomputable def inTwo (rows : List Row) (z : ℝ × ℝ) : ℝ := SolvedManyPeaksRows.openFound rows * log z.2 + smoothPart rows z

/-- Where it has two derivatives: at every rate if no unit is known to have failed in a window without an end, else at those above 0. -/
def domain (rows : List Row) : Set (ℝ × ℝ) := {z | 0 < z.1 ∧ (SolvedManyPeaksRows.openFound rows = 0 ∨ 0 < z.2)}

lemma isOpen_domain (rows : List Row) : IsOpen (domain rows) := by
  have h₁ : IsOpen {z : ℝ × ℝ | 0 < z.1} := isOpen_lt continuous_const continuous_fst
  have h₂ : IsOpen {z : ℝ × ℝ | 0 < z.2} := isOpen_lt continuous_const continuous_snd
  by_cases h : SolvedManyPeaksRows.openFound rows = 0
  · have : domain rows = {z : ℝ × ℝ | 0 < z.1} := by ext z; simp [domain, h]
    rwa [this]
  · have : domain rows = {z : ℝ × ℝ | 0 < z.1} ∩ {z : ℝ × ℝ | 0 < z.2} := by ext z; simp [domain, h]
    rw [this]; exact h₁.inter h₂

variable {rows : List Row}

lemma inTwo_eq (h : ∀ row ∈ rows, row.Legal) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) :
    logLik rows (scaleAt b (k / b)) b = inTwo rows (b, k) := split_rows h hb hk

lemma inTwo_smooth (h : ∀ row ∈ rows, row.Legal) : ContDiffOn ℝ 2 (inTwo rows) (domain rows) := by
  have hs : ContDiffOn ℝ 2 (smoothPart rows) (domain rows) := (smooth_rows h).mono fun z hz => ⟨hz.1, mem_univ _⟩
  by_cases h0 : SolvedManyPeaksRows.openFound rows = 0
  · refine hs.congr fun z _ => ?_
    simp [inTwo, h0]
  · refine ContDiffOn.add (contDiffOn_const.mul (contDiff_snd.contDiffOn.log fun z hz => ?_)) hs
    exact (hz.2.resolve_left h0).ne'

lemma mem_domain {b k : ℝ} (hb : 0 < b) (hk : 0 < k) : (b, k) ∈ domain rows := ⟨hb, Or.inr hk⟩

lemma one_le_nat : ((1 : ℕ) + 1 : WithTop ℕ∞) = 2 := by norm_num

lemma inTwo_deriv (h : ∀ row ∈ rows, row.Legal) {b k : ℝ} (hz : (b, k) ∈ domain rows) :
    HasDerivAt (fun k => inTwo rows (b, k)) (inRate (inTwo rows) (b, k)) k ∧
      HasDerivAt (fun k => inRate (inTwo rows) (b, k)) (inRate (inRate (inTwo rows)) (b, k)) k := by
  have h2 := inTwo_smooth h
  have h2' : ContDiffOn ℝ ((1:ℕ) + 1) (inTwo rows) (domain rows) := by simpa [one_add_one_eq_two] using h2
  have h1 : ContDiffOn ℝ 1 (inRate (inTwo rows)) (domain rows) := by simpa using inRate_smooth (isOpen_domain rows) h2'
  exact ⟨hasDeriv_inRate (isOpen_domain rows) (h2.of_le one_le_two) hz, hasDeriv_inRate (isOpen_domain rows) h1 hz⟩

lemma sum_hasDeriv {F F' : Row → ℝ → ℝ} {k : ℝ} (rows : List Row) (h : ∀ row, HasDerivAt (F row) (F' row k) k) :
    HasDerivAt (fun k => sumRows rows fun row => F row k) (sumRows rows fun row => F' row k) k :=
  hasDeriv_sumRows fun row _ => h row

lemma sum_neg {F : Row → ℝ} (h : ∀ row ∈ rows, F row ≤ 0) (hs : ∃ row ∈ rows, F row < 0) : sumRows rows F < 0 := by
  induction rows with
  | nil => simp at hs
  | cons r rows ih =>
    have hr := h r List.mem_cons_self
    have ht : ∀ row ∈ rows, F row ≤ 0 := fun row hrow => h row (List.mem_cons_of_mem _ hrow)
    have e : sumRows (r :: rows) F = F r + sumRows rows F := by simp [sumRows]
    rw [e]
    have hle : sumRows rows F ≤ 0 := by
      have : 0 ≤ sumRows rows fun row => -F row := by
        refine List.sum_nonneg fun x hx => ?_
        obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hx
        linarith [ht row hrow]
      rw [sumRows_neg] at this
      linarith
    obtain ⟨row, hrow, hneg⟩ := hs
    rcases List.mem_cons.mp hrow with rfl | hrow
    · linarith
    · linarith [ih ht ⟨row, hrow, hneg⟩]

/-- Minus the second slope in the rate is above 0 if the range of some row ends before its window does. -/
lemma bends_down_early (h : ∀ row ∈ rows, row.Legal) (hE : ∃ row ∈ rows, ∃ e, Row.EarlyAt e row) {b k : ℝ} (hb : 0 < b) (hk : 0 ≤ k)
    (hz : (b, k) ∈ domain rows) : inRate (inRate (inTwo rows)) (b, k) < 0 := by
  obtain ⟨row, hr, e, he⟩ := hE
  rcases hk.eq_or_lt with rfl | hk
  · -- at a rate of 0
    have h0 : SolvedManyPeaksRows.openFound rows = 0 := hz.2.resolve_right (lt_irrefl _)
    have first : ∀ k, HasDerivAt (fun k => inTwo rows (b, k)) (sumRows rows fun row => Row.smoothSlope row b k) k := by
      intro k
      have : (fun k => inTwo rows (b, k)) = fun k => sumRows rows fun row => Row.smoothPart row (b, k) := by
        funext k; simp [inTwo, h0, smoothPart]
      rw [this]
      exact sum_hasDeriv (F := fun row k => Row.smoothPart row (b, k)) rows fun row => hasDeriv_smooth row b k
    have hin : ∀ k, (b, k) ∈ domain rows := fun k => ⟨hb, Or.inl h0⟩
    have e₁ : (fun k => inRate (inTwo rows) (b, k)) = fun k => sumRows rows fun row => Row.smoothSlope row b k := by
      funext k; exact (inTwo_deriv h (hin k)).1.unique (first k)
    have second : HasDerivAt (fun k => inRate (inTwo rows) (b, k)) (sumRows rows fun row => Row.smoothBend row b 0) 0 := by
      rw [e₁]
      exact sum_hasDeriv (F := fun row k => Row.smoothSlope row b k) rows fun row => hasDeriv_smoothSlope row b 0
    rw [(inTwo_deriv h hz).2.unique second]
    -- each row has no unit of that kind
    have each : ∀ row ∈ rows, Row.openFound row = 0 := by
      intro r hr
      refine le_antisymm ?_ (mul_nonneg (r.parts (h r hr)).1.le (Row.alone_nonneg (h r hr)))
      rw [← h0]
      refine List.single_le_sum ?_ _ (List.mem_map.mpr ⟨r, hr, rfl⟩)
      intro x hx
      obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hx
      exact mul_nonneg (r.parts (h r hr)).1.le (Row.alone_nonneg (h r hr))
    exact sum_neg (fun r hr => (bend_at_zero (h r hr) (each r hr) hb).1) ⟨row, hr, (bend_at_zero (h row hr) (each row hr) hb).2 ⟨e, he⟩⟩
  · -- at a rate above 0: in the rate `alpha ^ (-b)` this is in `Rate.lean`
    obtain ⟨f', f'', hf⟩ := (falls_sample h hb).imp fun _ : True => ⟨row, hr, early_curved he⟩
    have hb' : ∀ k, 0 < k → 0 < k / b := fun k hk => div_pos hk hb
    have first : ∀ k, 0 < k → HasDerivAt (fun k => inTwo rows (b, k)) (f' (k / b) / b) k := by
      intro k hk
      have := (hf _ (hb' k hk)).1.comp k ((hasDerivAt_id k).div_const b)
      refine (this.congr_deriv (by simp; ring)).congr_of_eventuallyEq ?_
      filter_upwards [Ioi_mem_nhds hk] with k' hk' using (inTwo_eq h hb hk').symm
    have second : HasDerivAt (fun k => inRate (inTwo rows) (b, k)) (f'' (k / b) / b / b) k := by
      have := ((hf _ (hb' k hk)).2.1.comp k ((hasDerivAt_id k).div_const b)).div_const b
      refine (this.congr_deriv (by simp; ring)).congr_of_eventuallyEq ?_
      filter_upwards [Ioi_mem_nhds hk] with k' hk'
      exact (inTwo_deriv h (mem_domain hb hk')).1.unique (first k' hk')
    rw [(inTwo_deriv h hz).2.unique second]
    exact div_neg_of_neg_of_pos (div_neg_of_neg_of_pos ((hf _ (hb' k hk)).2.2.2 trivial) hb) hb

/-- **Minus the second slope in the rate is above 0**, at every rate above 0, and at a rate of 0 where that is in the domain. -/
theorem inRate_bends_down (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b k : ℝ} (hb : 0 < b) (hk : 0 ≤ k)
    (hz : (b, k) ∈ domain rows) : inRate (inRate (inTwo rows)) (b, k) < 0 := by
  obtain ⟨-, e, -, ⟨row, hr, he⟩, -⟩ := hD
  exact bends_down_early h ⟨row, hr, e, he⟩ hb hk hz

end Surpyval.SolvedManyPeaksBest

#print axioms Surpyval.SolvedManyPeaksBest.inRate_bends_down
