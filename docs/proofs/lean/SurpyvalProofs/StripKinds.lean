import SurpyvalProofs.CurvePeaks

/-!
# How to show of what kind a strip is

**Theorem 18 (a), (b) and (d)** of `docs/proofs/counting_peaks.rst` for a Weibull, for any rows, and the count with them in the page's own form (`peaks_counted_page`).

What is left to a program is arithmetic: the ranges that `StripData` asks for, and the signs at the ends. `lineK c₀ φ m b` is the rate on the line, `e ^ (c₀ + φ (b - m))`, and `x` the rate over that.
-/

open Real Set Filter Topology

namespace Surpyval

/-- What Theorem 18 (a) and (b) ask for on the shapes from `u` to `v`, which may be one shape: `|ℓ_c| ≤ s` on the line, `- ℓ_xx ≥ μ > 0` for `|x - 1| ≤ f < 1`, `δ = s / μ ≤ f`, and for `|x - 1| ≤ δ` the ranges `Q = [q₁, q₂]` of the second derivative along the line and
`C = [r₁, r₂]` of the derivative in `log k` of the slope along it. -/
structure StripData (rows : List Row) (φ u v m c₀ s μ f q₁ q₂ r₁ r₂ : ℝ) : Prop where
  start : 0 < u
  inside : m ∈ Icc u v
  mu : 0 < μ
  below : f < 1
  delta : s / μ ≤ f
  small : ∀ b ∈ Icc u v, |rateSum rows b (lineK c₀ φ m b)| ≤ s
  steep : ∀ b ∈ Icc u v, ∀ x, |x - 1| ≤ f → μ ≤ bendSum rows b (x * lineK c₀ φ m b) / x ^ 2
  rangeQ : ∀ b ∈ Icc u v, ∀ x, |x - 1| ≤ s / μ → (sumRows rows fun row => row.bendsAlong φ b (x * lineK c₀ φ m b)) ∈ Icc q₁ q₂
  rangeC : ∀ b ∈ Icc u v, ∀ x, |x - 1| ≤ s / μ → (sumRows rows fun row => row.inRateMoves φ b (x * lineK c₀ φ m b)) ∈ Icc r₁ r₂

/-- The first range of (b), `D₀ + [u - m, v - m] Q + [- δ / (1 - δ), δ] C`, holds `y`. -/
def InSlopes (D₀ u v m δ q₁ q₂ r₁ r₂ y : ℝ) : Prop :=
  ∃ b ∈ Icc u v, ∃ q ∈ Icc q₁ q₂, ∃ t ∈ Icc (-(δ / (1 - δ))) δ, ∃ r ∈ Icc r₁ r₂, D₀ + (b - m) * q + t * r = y

/-- The second, `Q + [0, max C ^ 2 / ((1 - δ) ^ 2 μ)]`, holds `y`. -/
def InBends (δ μ q₁ q₂ r₁ r₂ y : ℝ) : Prop :=
  ∃ q ∈ Icc q₁ q₂, ∃ w ∈ Icc 0 (max (r₁ ^ 2) (r₂ ^ 2) / ((1 - δ) ^ 2 * μ)), q + w = y

/-- The slope of the log-likelihood in `k` as `k → 0`, `σ` of the page, where every row known to have failed has a window that ends. -/
noncomputable def startSlope (rows : List Row) (b : ℝ) : ℝ :=
  sumRows rows fun row => row.n * (onEnd (fun r => hazSize row.l r b / 2) row.r - onEnd (fun q => hazSize row.aliveAt q b / 2) row.goneBy - hazSize row.l row.aliveAt b)

/-- **The first kind**: no point of the strip has both slopes 0. -/
def FirstKind (rows : List Row) (u v : ℝ) : Prop := ∀ b ∈ Icc u v, ∀ k, 0 < k → ¬FlatAt rows b k

/-- **The second kind**: the first range does not hold 0. -/
def SecondKind (rows : List Row) (u v : ℝ) : Prop :=
  ∃ φ m c₀ s μ f q₁ q₂ r₁ r₂, StripData rows φ u v m c₀ s μ f q₁ q₂ r₁ r₂ ∧ ¬InSlopes (lineSum rows φ m (exp c₀)) u v m (s / μ) q₁ q₂ r₁ r₂ 0

/-- One end of a strip: the first range for that one shape does not hold 0, and `D₀` is the slope along a line there, in the middle of the range. The line can be another than the strip's. -/
def EndKind (rows : List Row) (b D₀ : ℝ) : Prop :=
  ∃ φ c₀ s μ f q₁ q₂ r₁ r₂, StripData rows φ b b b c₀ s μ f q₁ q₂ r₁ r₂ ∧ D₀ = lineSum rows φ b (exp c₀) ∧ ¬InSlopes D₀ b b b (s / μ) q₁ q₂ r₁ r₂ 0

/-- **The third kind**: the second range does not hold 0, and the first, for one end alone, does not at either. `L` and `R` are the slopes at the two ends. -/
def ThirdKind (rows : List Row) (φ u v L R : ℝ) : Prop :=
  (∃ m c₀ s μ f q₁ q₂ r₁ r₂, StripData rows φ u v m c₀ s μ f q₁ q₂ r₁ r₂ ∧ ¬InBends (s / μ) μ q₁ q₂ r₁ r₂ 0) ∧ EndKind rows u L ∧ EndKind rows v R

/-! ## Slopes in `log k` and in `k` -/

/-- In `log k` the slope along the line moves as `inRate` does along the line. -/
lemma hasDeriv_line_log {row : Row} (h : row.Legal) {b : ℝ} (hb : 0 < b) (φ c : ℝ) : HasDerivAt (fun c => row.alongLine φ b (exp c)) (row.inRateMoves φ b (exp c)) c := by
  obtain ⟨-, hl, hls, hstop, hlr, -⟩ := Row.parts h
  have dz : ∀ p q : ℝ, HasDerivAt (fun c => exp c * hazSize p q b) (exp c * hazSize p q b) c := fun p q => (hasDerivAt_exp c).mul_const _
  have part : ∀ p q : ℝ, 0 ≤ p → p < q → HasDerivAt (fun c => etaOf (exp c * hazSize p q b) * (φ + ageMean p q b))
      (etaOf (exp c * hazSize p q b) * (1 - exp c * hazSize p q b - etaOf (exp c * hazSize p q b)) * (φ + ageMean p q b)) c := fun p q hp hpq => by
    have hz := mul_pos (exp_pos c) (hazSize_pos hp hpq hb)
    refine ((HasDerivAt.comp c (hasDeriv_etaOf hz) (dz p q)).mul_const _).congr_deriv ?_
    have := hz.ne'
    generalize exp c * hazSize p q b = z at *
    field_simp
  have h1 : HasDerivAt (fun _ : ℝ => row.exact * (φ + log row.aliveAt)) 0 c := hasDerivAt_const c _
  refine ((((h1.sub ((dz row.l row.aliveAt).mul_const (φ + ageMean row.l row.aliveAt b))).add
    (hasDeriv_onEnd (F := fun c q => etaOf (exp c * hazSize row.aliveAt q b) * (φ + ageMean row.aliveAt q b))
      (G := fun c q => etaOf (exp c * hazSize row.aliveAt q b) * (1 - exp c * hazSize row.aliveAt q b - etaOf (exp c * hazSize row.aliveAt q b)) * (φ + ageMean row.aliveAt q b))
      fun q hq => part _ _ (hl.trans hls) (WithTop.coe_lt_coe.mp (hq ▸ hstop)))).sub
    (hasDeriv_onEnd (F := fun c r => etaOf (exp c * hazSize row.l r b) * (φ + ageMean row.l r b))
      (G := fun c r => etaOf (exp c * hazSize row.l r b) * (1 - exp c * hazSize row.l r b - etaOf (exp c * hazSize row.l r b)) * (φ + ageMean row.l r b))
      fun q hq => part _ _ hl (WithTop.coe_lt_coe.mp (hq ▸ hlr)))).const_mul row.n).congr_deriv ?_
  unfold Row.inRateMoves; ring

/-- The mean value theorem from `a` to `b`, whichever is first. -/
lemma mean_step {g g' : ℝ → ℝ} {I : Set ℝ} (hI : Convex ℝ I) (d : ∀ x ∈ I, HasDerivAt g (g' x) x) {a b : ℝ} (ha : a ∈ I) (hb : b ∈ I) : ∃ z ∈ I, g b = g a + (b - a) * g' z := by
  have key : ∀ a b, a ∈ I → b ∈ I → a < b → ∃ z ∈ I, g b - g a = (b - a) * g' z := fun a b ha hb hab => by
    have sub : Icc a b ⊆ I := hI.ordConnected.out ha hb
    obtain ⟨z, hz, e⟩ := exists_hasDerivAt_eq_slope g g' hab (fun z hz => (d z (sub hz)).continuousAt.continuousWithinAt) fun z hz => d z (sub ⟨hz.1.le, hz.2.le⟩)
    refine ⟨z, sub ⟨hz.1.le, hz.2.le⟩, ?_⟩
    rw [e]; have : b - a ≠ 0 := by linarith
    field_simp
  rcases lt_trichotomy a b with k | k | k
  · obtain ⟨z, hz, e⟩ := key a b ha hb k; exact ⟨z, hz, by linarith⟩
  · exact ⟨a, ha, by rw [k]; ring⟩
  · obtain ⟨z, hz, e⟩ := key b a hb ha k; exact ⟨z, hz, by linarith⟩

section Strip

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
include h

/-- **Theorem 18 (a)**: next to the rate `K` there is one with the slope 0, within `s / μ` of it as a share. -/
theorem rate_near {b K s μ f : ℝ} (hb : 0 < b) (hK : 0 < K) (hμ : 0 < μ) (hf : f < 1) (hδ : s / μ ≤ f) (small : |rateSum rows b K| ≤ s)
    (steep : ∀ x, |x - 1| ≤ f → μ ≤ bendSum rows b (x * K) / x ^ 2) : ∃ x, |x - 1| ≤ s / μ ∧ 0 < x ∧ rateSum rows b (x * K) = 0 := by
  have s0 : 0 ≤ s := (abs_nonneg _).trans small
  have δ0 : 0 ≤ s / μ := div_nonneg s0 hμ.le
  have pos : ∀ x, |x - 1| ≤ f → 0 < x := fun x hx => by linarith [(abs_le.mp hx).1]
  have share : ∀ (F : Row → ℝ) (c : ℝ), (sumRows rows fun row => F row / c) = sumRows rows F / c := fun F c => by
    unfold sumRows; simp only [div_eq_mul_inv]; rw [List.sum_map_mul_right]
  have d : ∀ x ∈ Icc (1 - f) (1 + f), HasDerivAt (fun x => rateSum rows b (x * K) / x) (-(bendSum rows b (x * K) / x ^ 2)) x := fun x hx => by
    have x0 := pos x (abs_le.mpr ⟨by linarith [hx.1], by linarith [hx.2]⟩)
    have k := hasDeriv_sumRows (F := fun row x => row.inRate b (x * K) / x) (F' := fun row x => -(row.bendsInRate b (x * K) / x ^ 2)) fun row hr => (Row.hasDeriv_rate (h row hr) hb hK x0).2
    rw [sumRows_neg, share] at k
    refine k.congr_of_eventuallyEq (Eventually.of_forall fun y => ?_)
    exact (share _ _).symm
  have one : (1:ℝ) ∈ Icc (1 - f) (1 + f) := ⟨by linarith, by linarith⟩
  have right : 1 + s / μ ∈ Icc (1 - f) (1 + f) := ⟨by linarith, by linarith⟩
  have left : 1 - s / μ ∈ Icc (1 - f) (1 + f) := ⟨by linarith, by linarith⟩
  have es : s / μ * μ = s := div_mul_cancel₀ _ hμ.ne'
  have slope : ∀ z ∈ Icc (1 - f) (1 + f), μ ≤ bendSum rows b (z * K) / z ^ 2 := fun z hz => steep z (abs_le.mpr ⟨by linarith [hz.1], by linarith [hz.2]⟩)
  obtain ⟨a1, a2⟩ := abs_le.mp small
  -- the slope in `k` is not above 0 at `1 + δ` and not below 0 at `1 - δ`
  have hi : rateSum rows b ((1 + s / μ) * K) / (1 + s / μ) ≤ 0 := by
    obtain ⟨z, hz, e⟩ := mean_step (convex_Icc _ _) d one right
    simp only [one_mul, div_one] at e
    rw [e]
    have := mul_le_mul_of_nonneg_left (slope z hz) δ0
    linarith
  have lo : 0 ≤ rateSum rows b ((1 - s / μ) * K) / (1 - s / μ) := by
    obtain ⟨z, hz, e⟩ := mean_step (convex_Icc _ _) d one left
    simp only [one_mul, div_one] at e
    rw [e]
    have := mul_le_mul_of_nonneg_left (slope z hz) δ0
    linarith
  have cont : ContinuousOn (fun x => rateSum rows b (x * K) / x) (Icc (1 - s / μ) (1 + s / μ)) := fun x hx =>
    (d x ⟨by linarith [hx.1], by linarith [hx.2]⟩).continuousAt.continuousWithinAt
  obtain ⟨x, hx, e⟩ := intermediate_value_Icc' (by linarith) cont ⟨hi, lo⟩
  have hx' : |x - 1| ≤ s / μ := abs_le.mpr ⟨by linarith [hx.1], by linarith [hx.2]⟩
  have x0 := pos x (hx'.trans hδ)
  exact ⟨x, hx', x0, by simpa [x0.ne'] using e⟩

section Data

variable {φ u v m c₀ s μ f q₁ q₂ r₁ r₂ : ℝ} (hD : StripData rows φ u v m c₀ s μ f q₁ q₂ r₁ r₂)
include hD

/-- (a) over the strip: every rate with the slope 0 is within `δ` of the line. -/
lemma best_near (hs : ∃ row ∈ rows, row.Says) {b k : ℝ} (hb : b ∈ Icc u v) (hk : 0 < k) (h0 : rateSum rows b k = 0) : ∃ x, |x - 1| ≤ s / μ ∧ 0 < x ∧ k = x * lineK c₀ φ m b := by
  have b0 := hD.start.trans_le hb.1
  obtain ⟨x, h1, h2, h3⟩ := rate_near h b0 (lineK_pos c₀ φ m b) hD.mu hD.below hD.delta (hD.small b hb) (hD.steep b hb)
  refine ⟨x, h1, h2, ?_⟩
  have p := mul_pos h2 (lineK_pos c₀ φ m b)
  have t := best_rate h hs b0 (c₀ := log k) (by rw [exp_log hk]; exact h0)
  by_contra hne
  have hc : log (x * lineK c₀ φ m b) ≠ log k := fun e => hne (log_injOn_pos (mem_Ioi.mpr hk) (mem_Ioi.mpr p) e.symm)
  rcases lt_or_gt_of_ne hc with lt | lt
  · have := t.2.1 _ lt; rw [exp_log p, h3] at this; exact lt_irrefl _ this
  · have := t.2.2 _ lt; rw [exp_log p, h3] at this; exact lt_irrefl _ this

/-- **Theorem 18 (b), the slope of the curve.** -/
theorem slope_in_range {b x : ℝ} (hb : b ∈ Icc u v) (hx : |x - 1| ≤ s / μ) :
    InSlopes (lineSum rows φ m (exp c₀)) u v m (s / μ) q₁ q₂ r₁ r₂ (lineSum rows φ b (x * lineK c₀ φ m b)) := by
  have δ0 : 0 ≤ s / μ := (abs_nonneg _).trans hx
  have δ1 : s / μ < 1 := hD.delta.trans_lt hD.below
  have x0 : 0 < x := by linarith [(abs_le.mp hx).1]
  -- along the line from the middle
  obtain ⟨z, hz, e1⟩ := mean_step (convex_Icc u v) (g := fun b => lineSum rows φ b (lineK c₀ φ m b)) (g' := fun b => sumRows rows fun row => row.bendsAlong φ b (lineK c₀ φ m b))
    (fun b hb => hasDeriv_sumRows (F := fun row b => row.alongLine φ b (lineK c₀ φ m b)) (F' := fun row b => row.bendsAlong φ b (lineK c₀ φ m b)) fun row hr =>
      Row.hasDeriv_alongLine (h row hr) (hasDeriv_lineK c₀ φ m b) (lineK_pos c₀ φ m b) (hD.start.trans_le hb.1)) hD.inside hb
  have em : lineK c₀ φ m m = exp c₀ := by unfold lineK; simp
  simp only [em] at e1
  -- then in `log k`
  have lx : log x ∈ Icc (-(s / μ / (1 - s / μ))) (s / μ) := by
    have x1 := (abs_le.mp hx)
    refine ⟨?_, by linarith [log_le_sub_one_of_pos x0]⟩
    have g := one_sub_inv_le_log_of_pos x0
    have : x⁻¹ ≤ (1 - s / μ)⁻¹ := inv_anti₀ (by linarith) (by linarith)
    have e : -(s / μ / (1 - s / μ)) = 1 - (1 - s / μ)⁻¹ := by
      have : 1 - s / μ ≠ 0 := by linarith
      field_simp; ring
    rw [e]; linarith
  have between : ∀ t ∈ uIcc 0 (log x), |exp t - 1| ≤ s / μ := fun t ht => by
    have x1 := abs_le.mp hx
    rcases le_total 0 (log x) with c | c
    · rw [uIcc_of_le c] at ht
      have a := exp_le_exp.mpr ht.2; have a' := exp_le_exp.mpr ht.1
      rw [exp_log x0] at a; rw [exp_zero] at a'
      exact abs_le.mpr ⟨by linarith, by linarith⟩
    · rw [uIcc_of_ge c] at ht
      have a := exp_le_exp.mpr ht.2; have a' := exp_le_exp.mpr ht.1
      rw [exp_log x0] at a'; rw [exp_zero] at a
      exact abs_le.mpr ⟨by linarith, by linarith⟩
  have b0 := hD.start.trans_le hb.1
  have ek : ∀ t, exp (t + log (lineK c₀ φ m b)) = exp t * lineK c₀ φ m b := fun t => by rw [exp_add, exp_log (lineK_pos _ _ _ _)]
  obtain ⟨t, ht, e2⟩ := mean_step (convex_uIcc 0 (log x)) (g := fun t => lineSum rows φ b (exp (t + log (lineK c₀ φ m b))))
    (g' := fun t => sumRows rows fun row => row.inRateMoves φ b (exp (t + log (lineK c₀ φ m b))))
    (fun t _ => HasDerivAt.comp_add_const t (log (lineK c₀ φ m b)) (hasDeriv_sumRows (F := fun row c => row.alongLine φ b (exp c)) (F' := fun row c => row.inRateMoves φ b (exp c)) fun row hr =>
      hasDeriv_line_log (h row hr) b0 φ _)) left_mem_uIcc right_mem_uIcc
  simp only [ek, exp_zero, one_mul, exp_log x0, sub_zero] at e2
  refine ⟨b, hb, _, by simpa only [one_mul] using hD.rangeQ z hz 1 (by simpa using δ0), log x, lx, _, hD.rangeC b hb _ (between t ht), ?_⟩
  rw [e2, e1]

omit h in
/-- **Theorem 18 (b), the slope of that.** -/
theorem bend_in_range {b x : ℝ} (hb : b ∈ Icc u v) (hx : |x - 1| ≤ s / μ) : InBends (s / μ) μ q₁ q₂ r₁ r₂ (curveBend rows φ b (x * lineK c₀ φ m b)) := by
  have δ1 : s / μ < 1 := hD.delta.trans_lt hD.below
  have x1 : 1 - s / μ ≤ x := by linarith [(abs_le.mp hx).1]
  have x0 : 0 < x := by linarith
  have B := hD.steep b hb x (hx.trans hD.delta)
  rw [le_div_iff₀ (by positivity)] at B
  have B' : (1 - s / μ) ^ 2 * μ ≤ bendSum rows b (x * lineK c₀ φ m b) := by
    have : (1 - s / μ) ^ 2 ≤ x ^ 2 := pow_le_pow_left₀ (by linarith) x1 2
    nlinarith [hD.mu]
  have lo : 0 < (1 - s / μ) ^ 2 * μ := mul_pos (pow_pos (by linarith) 2) hD.mu
  obtain ⟨c1, c2⟩ := hD.rangeC b hb x hx
  refine ⟨_, hD.rangeQ b hb x hx, _, ⟨div_nonneg (sq_nonneg _) (lo.le.trans B'), ?_⟩, rfl⟩
  have sq : (sumRows rows fun row => row.inRateMoves φ b (x * lineK c₀ φ m b)) ^ 2 ≤ max (r₁ ^ 2) (r₂ ^ 2) := by
    generalize (sumRows rows fun row => row.inRateMoves φ b (x * lineK c₀ φ m b)) = y at *
    rcases le_total 0 y with c | c
    · exact (pow_le_pow_left₀ c c2 2).trans (le_max_right _ _)
    · exact (by nlinarith : y ^ 2 ≤ r₁ ^ 2).trans (le_max_left _ _)
  exact div_le_div₀ ((sq_nonneg _).trans sq) sq lo B'

end Data

/-! ## The kinds -/

/-- A strip of the second kind has no point with both slopes 0. -/
theorem second_is_first {u v : ℝ} (hs : ∃ row ∈ rows, row.Says) (H : SecondKind rows u v) : FirstKind rows u v := by
  obtain ⟨φ, m, c₀, s, μ, f, q₁, q₂, r₁, r₂, hD, no⟩ := H
  rintro b hb k hk ⟨h0, h1⟩
  obtain ⟨x, h2, -, rfl⟩ := best_near h hD hs hb hk h0
  have := slope_in_range h hD hb h2
  rw [show lineSum rows φ b (x * lineK c₀ φ m b) = 0 from h1 φ] at this
  exact no this

/-- At an end of the third kind the slope of the curve has the sign of `D₀`. -/
lemma end_sign {b D₀ : ℝ} (hs : ∃ row ∈ rows, row.Says) (H : EndKind rows b D₀) {k : ℝ} (hk : 0 < k) (h0 : rateSum rows b k = 0) (ψ : ℝ) : 0 < D₀ * lineSum rows ψ b k := by
  obtain ⟨φ, c₀, s, μ, f, q₁, q₂, r₁, r₂, hD, rfl, no⟩ := H
  rw [line_same h0 ψ φ]
  obtain ⟨x, h2, -, rfl⟩ := best_near h hD hs ⟨le_rfl, le_rfl⟩ hk h0
  obtain ⟨b', hb', q, hq, t, ht, r, hr, e⟩ := slope_in_range h hD ⟨le_rfl, le_rfl⟩ h2
  have eb : b' = b := le_antisymm hb'.2 hb'.1
  subst eb
  rw [← e]
  generalize lineSum rows φ b' (exp c₀) = D at *
  simp only [sub_self, zero_mul, add_zero] at e ⊢
  by_contra hc
  -- else the range holds 0
  have δ0 : 0 ≤ s / μ := (abs_nonneg _).trans h2
  have δ1 : s / μ < 1 := hD.delta.trans_lt hD.below
  have l0 : -(s / μ / (1 - s / μ)) ≤ 0 := neg_nonpos.mpr (div_nonneg δ0 (by linarith))
  refine no ⟨b', hb', q, hq, ?_⟩
  by_cases z : t * r = 0
  · have : D = 0 := by rw [z] at hc; nlinarith
    exact ⟨0, ⟨l0, δ0⟩, r, hr, by rw [this]; ring⟩
  · -- the share `y` of the way at which it is 0
    have y0 : 0 ≤ -D / (t * r) ∧ -D / (t * r) ≤ 1 := by
      rcases lt_or_gt_of_ne z with k | k
      · have : 0 ≤ D := by by_contra hD; nlinarith [mul_pos_of_neg_of_neg (not_le.mp hD) (by linarith : D + t * r < 0)]
        have h2 : D + t * r ≤ 0 := by by_contra hc'; exact hc (mul_pos (by linarith) (not_le.mp hc'))
        exact ⟨div_nonneg_of_nonpos (by linarith) k.le, by rw [div_le_one_of_neg k]; linarith⟩
      · have : D ≤ 0 := by by_contra hD; exact hc (mul_pos (not_le.mp hD) (by linarith [not_le.mp hD]))
        have h2 : 0 ≤ D + t * r := by by_contra hc'; exact hc (mul_pos_of_neg_of_neg (by linarith [not_le.mp hc']) (not_le.mp hc'))
        exact ⟨div_nonneg (by linarith) k.le, by rw [div_le_one k]; linarith⟩
    refine ⟨-D / (t * r) * t, ⟨?_, ?_⟩, r, hr, ?_⟩
    · nlinarith [ht.1, y0.1, y0.2, mul_nonneg y0.1 (by linarith [ht.1] : 0 ≤ t + s / μ / (1 - s / μ))]
    · nlinarith [ht.2, y0.1, y0.2, mul_nonneg y0.1 (by linarith [ht.2] : 0 ≤ s / μ - t)]
    · have hr : r ≠ 0 := fun e => z (by rw [e, mul_zero])
      have ht : t ≠ 0 := fun e => z (by rw [e, zero_mul])
      field_simp; ring

/-- A strip of the third kind is a `CurvedStrip`, and the slope goes over 0 from above to below exactly if `L > 0` and `R < 0`. -/
theorem third_is_curved {φ u v L R : ℝ} (hs : ∃ row ∈ rows, row.Says) (huv : u < v) (H : ThirdKind rows φ u v L R) : CurvedStrip rows φ u v ∧ (GoesOver rows φ u v ↔ 0 < L ∧ R < 0) := by
  obtain ⟨⟨m, c₀, s, μ, f, q₁, q₂, r₁, r₂, hD, no⟩, HL, HR⟩ := H
  have there : ∀ b ∈ Icc u v, ∃ k, 0 < k ∧ rateSum rows b k = 0 := fun b hb => by
    obtain ⟨x, -, h2, h3⟩ := rate_near h (hD.start.trans_le hb.1) (lineK_pos c₀ φ m b) hD.mu hD.below hD.delta (hD.small b hb) (hD.steep b hb)
    exact ⟨_, mul_pos h2 (lineK_pos _ _ _ _), h3⟩
  have δ0 : 0 ≤ s / μ := div_nonneg ((abs_nonneg _).trans (hD.small m hD.inside)) hD.mu.le
  have δ1 : s / μ < 1 := hD.delta.trans_lt hD.below
  have qq : q₁ ≤ q₂ := by have := hD.rangeQ m hD.inside 1 (by simpa using δ0); exact this.1.trans this.2
  have top0 : 0 ≤ max (r₁ ^ 2) (r₂ ^ 2) / ((1 - s / μ) ^ 2 * μ) := div_nonneg ((sq_nonneg _).trans (le_max_left _ _)) (mul_nonneg (sq_nonneg _) hD.mu.le)
  -- the second range is on one side of 0
  have side : (∀ y, InBends (s / μ) μ q₁ q₂ r₁ r₂ y → y < 0) ∨ ∀ y, InBends (s / μ) μ q₁ q₂ r₁ r₂ y → 0 < y := by
    by_cases c : 0 < q₁
    · exact Or.inr fun y ⟨q, hq, w, hw, e⟩ => by linarith [hq.1, hw.1]
    · refine Or.inl fun y ⟨q, hq, w, hw, e⟩ => ?_
      by_contra hy
      by_cases c2 : 0 ≤ q₂
      · exact no ⟨0, ⟨not_lt.mp c, c2⟩, 0, ⟨le_rfl, top0⟩, add_zero 0⟩
      · exact no ⟨q, hq, -q, ⟨by linarith [hq.2], by linarith [hw.2, not_lt.mp hy]⟩, by ring⟩
  have bendAt : ∀ b ∈ Icc u v, ∀ k, 0 < k → rateSum rows b k = 0 → InBends (s / μ) μ q₁ q₂ r₁ r₂ (curveBend rows φ b k) := fun b hb k hk h0 => by
    obtain ⟨x, h1, -, rfl⟩ := best_near h hD hs hb hk h0
    exact bend_in_range hD hb h1
  refine ⟨⟨hD.start, huv, there, fun b hb k hk h0 => ?_, ?_, fun k hk h0 e => ?_, fun k hk h0 e => ?_⟩, ?_⟩
  · obtain ⟨x, h1, h2, rfl⟩ := best_near h hD hs hb hk h0
    have := hD.mu.trans_le (hD.steep b hb x (h1.trans hD.delta))
    exact (div_pos_iff_of_pos_right (by positivity)).mp this
  · exact side.imp (fun c b hb k hk h0 => c _ (bendAt b hb k hk h0)) fun c b hb k hk h0 => c _ (bendAt b hb k hk h0)
  · have := end_sign h hs HL hk h0 φ; rw [e, mul_zero] at this; exact lt_irrefl _ this
  · have := end_sign h hs HR hk h0 φ; rw [e, mul_zero] at this; exact lt_irrefl _ this
  · constructor
    · rintro ⟨g1, g2⟩
      obtain ⟨k, hk, h0⟩ := there u ⟨le_rfl, huv.le⟩
      obtain ⟨k', hk', h0'⟩ := there v ⟨huv.le, le_rfl⟩
      have a := end_sign h hs HL hk h0 φ
      have a' := end_sign h hs HR hk' h0' φ
      exact ⟨pos_of_mul_pos_left a (g1 k hk h0).le, by have := g2 k' hk' h0'; by_contra hc; nlinarith [not_lt.mp hc]⟩
    · rintro ⟨hL, hR⟩
      refine ⟨fun k hk h0 => pos_of_mul_pos_right (end_sign h hs HL hk h0 φ) hL.le, fun k hk h0 => ?_⟩
      have := end_sign h hs HR hk h0 φ
      by_contra hc; nlinarith [not_lt.mp hc]

/-- Every row known to have failed has a window that ends. Then at every scale the slope in `log k` is at most `k σ`, by the concavity. -/
lemma rate_below_start {b k : ℝ} (b0 : 0 < b) (hk : 0 < k) (win : ∀ row ∈ rows, row.Gone → row.r ≠ ⊤) : rateSum rows b k ≤ k * startSlope rows b := by
  have shut : ∀ row ∈ rows, ¬row.FailedOpen := fun row hr ⟨e, g⟩ => win row hr g e
  have bal : sumRows rows (Row.balance b) = b * startSlope rows b := by
    unfold startSlope
    rw [← sumRows_scaled]
    refine sumRows_congr fun row hr => ?_
    have no := shut row hr
    obtain ⟨-, -, -, -, -, hkind⟩ := Row.parts (h row hr)
    unfold Row.FailedOpen at no
    unfold Row.balance hazSize
    generalize row.r = r at *
    generalize row.goneBy = q at *
    have := b0.ne'
    induction r with
    | top =>
      have hq : q = ⊤ := by by_contra hc; exact no ⟨rfl, Or.inr hc⟩
      subst hq
      simp only [gEnd_top]; field_simp; ring
    | coe r =>
      rcases hkind with ⟨h1, rfl, -⟩ | ⟨h1, h2⟩
      · simp only [h1, gEnd_top, gEnd_coe]; field_simp; ring
      · induction q with
        | top => exact absurd h2 (not_le.mpr (WithTop.coe_lt_top r))
        | coe q => simp only [h1, gEnd_coe]; field_simp; ring
  have near := tendsto_sumRows (U := 𝓝[>] (0:ℝ)) (F := fun row x => row.inRate b (x * b) / x) fun row hr => row_near (h row hr) b0 (shut row hr)
  have x0 : 0 < k / b := div_pos hk b0
  have flat : (sumRows rows fun row => row.inRate b (k / b * b) / (k / b)) = rateSum rows b k / (k / b) := by
    rw [div_mul_cancel₀ _ b0.ne']
    unfold sumRows rateSum sumRows; simp only [div_eq_mul_inv]; rw [List.sum_map_mul_right]
  have : rateSum rows b k / (k / b) ≤ sumRows rows (Row.balance b) := by
    refine ge_of_tendsto near ?_
    filter_upwards [Ioo_mem_nhdsGT x0] with y hy
    rw [← flat]; exact slope_anti h b0 hy.1 hy.2.le
  rw [bal, div_le_iff₀ x0] at this
  calc rateSum rows b k ≤ _ := this
    _ = _ := by have := b0.ne'; field_simp

/-- **Theorem 18 (d), the first half.** Every row known to have failed has a window that ends, and `σ < 0` all over the strip. -/
theorem first_by_start {u v : ℝ} (hu : 0 < u) (win : ∀ row ∈ rows, row.Gone → row.r ≠ ⊤) (neg : ∀ b ∈ Icc u v, startSlope rows b < 0) : FirstKind rows u v := by
  rintro b hb k hk ⟨h0, -⟩
  have := rate_below_start h (hu.trans_le hb.1) hk win
  rw [show rateSum rows b k = 0 from h0] at this
  nlinarith [neg b hb]

/-- **Theorem 18 (d), the second half.** At the rate `K b`, any function of the shape, the slope in `log k` is below 0, and up to it the slope with the hazard at the age `e ^ τ` held is not 0. -/
theorem first_by_rate {u v τ : ℝ} (hu : 0 < u) {K : ℝ → ℝ} (hK : ∀ b ∈ Icc u v, 0 < K b) (neg : ∀ b ∈ Icc u v, rateSum rows b (K b) < 0)
    (held : ∀ b ∈ Icc u v, ∀ k, 0 < k → k ≤ K b → lineSum rows (-τ) b k ≠ 0) : FirstKind rows u v := by
  rintro b hb k hk ⟨h0, h1⟩
  have b0 := hu.trans_le hb.1
  rcases le_total k (K b) with c | c
  · exact held b hb k hk c (h1 _)
  · have slope : ∀ k, (sumRows rows fun row => row.inRate b (k / b * b) / (k / b)) = rateSum rows b k / (k / b) := fun k => by
      rw [div_mul_cancel₀ _ b0.ne']
      unfold sumRows rateSum sumRows; simp only [div_eq_mul_inv]; rw [List.sum_map_mul_right]
    have a := slope_anti h b0 (div_pos (hK b hb) b0) (div_le_div_of_nonneg_right c b0.le)
    rw [slope, slope, show rateSum rows b k = 0 from h0, zero_div] at a
    exact absurd a (not_le.mpr (div_neg_of_neg_of_pos (neg b hb) (div_pos (hK b hb) b0)))

/-! ## The count -/

/-- **Theorem 18, with the ends of Theorems 16 and 17.** The shapes from `e 0` to `e n` are cut into strips, each of the first, second or third kind of the page. Then the likelihood has exactly as many peaks as there are strips of the third kind with a slope above 0 at the left end and below 0 at
the right. -/
theorem peaks_counted_page {P T g : ℝ} (hs : ∃ row ∈ rows, row.Says) (e φ L R : ℕ → ℝ) {n : ℕ} (hn : 0 < n) (order : ∀ i < n, e i < e (i + 1))
    (near : ∀ row ∈ rows, row.Within (e 0)) (hR : ∃ row ∈ rows, row.l = 0 ∧ 0 < row.aliveAt) (small : (sumRows rows fun row => row.n * row.smallCost (e 0) (oneMost rows (e 0))) < 0)
    (hE : EndsAt rows P T g) (large : SteepEnough rows P T g (e n))
    (strips : ∀ i < n, FirstKind rows (e i) (e (i + 1)) ∨ SecondKind rows (e i) (e (i + 1)) ∨ ThirdKind rows (φ i) (e i) (e (i + 1)) (L i) (R i)) :
    {p : ℝ × ℝ | IsPeak rows p.1 p.2}.encard = {i | i < n ∧ ThirdKind rows (φ i) (e i) (e (i + 1)) (L i) (R i) ∧ 0 < L i ∧ R i < 0}.encard := by
  rw [peaks_counted_whole h hs e φ hn order near hR small hE large fun i hi => ?_]
  · congr 1
    ext i
    constructor
    · rintro ⟨hi, hC, hG⟩
      obtain ⟨alpha, beta, hp, hb, -⟩ := (peaks_on_strip h hs hC).1 hG
      have no : ¬FirstKind rows (e i) (e (i + 1)) := fun hc => hc beta ⟨hb.1.le, hb.2.le⟩ _ (mul_pos hp.2.1 (rpow_pos_of_pos hp.1 _)) (peak_flatAt h hp)
      have H := ((strips i hi).resolve_left no).resolve_left fun hc => no (second_is_first h hs hc)
      exact ⟨hi, H, (third_is_curved h hs (order i hi) H).2.mp hG⟩
    · rintro ⟨hi, H, hLR⟩
      exact ⟨hi, (third_is_curved h hs (order i hi) H).1, (third_is_curved h hs (order i hi) H).2.mpr hLR⟩
  · rcases strips i hi with hc | hc | hc
    · exact Or.inl hc
    · exact Or.inl (second_is_first h hs hc)
    · exact Or.inr (third_is_curved h hs (order i hi) hc).1

end Strip

end Surpyval

#print axioms Surpyval.peaks_counted_page
#print axioms Surpyval.first_by_start
#print axioms Surpyval.first_by_rate
