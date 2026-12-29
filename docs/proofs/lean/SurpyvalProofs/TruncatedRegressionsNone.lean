import SurpyvalProofs.TruncatedRegressionsRows
import SurpyvalProofs.NormalSeparation

/-!
# When there is no best answer

Theorem 6 of `docs/proofs/truncated_regressions.rst`, for the three laws at once and any rows in any windows. What it takes of a law is that the slope `ψ` of its log density
falls strictly and is 0 at 0 (`Peaked`): `sev_peaked`, `logistic_peaked`, `normal_peaked`.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

/-- A log-concave law whose density is highest at 0, and has a log that is strictly concave. -/
structure Peaked (F g ψ : ℝ → ℝ) : Prop extends LogConcaveLaw F g ψ where
  strict : StrictAnti ψ
  mode : ψ 0 = 0

theorem sev_peaked : Peaked (fun z => 1 - exp (-exp z)) (fun z => exp (z - exp z)) (fun z => 1 - exp z) := ⟨sev_law, sev_slope_falls, by simp⟩

theorem logistic_peaked : Peaked (fun z => (1 + exp (-z))⁻¹) (fun z => (1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹)) (fun z => 1 - 2 * (1 + exp (-z))⁻¹) :=
  ⟨logistic_law, fun x y h => by
    have : (1 + exp (-x))⁻¹ < (1 + exp (-y))⁻¹ := inv_strictAnti₀ (by positivity) (by linarith [exp_lt_exp.2 (neg_lt_neg h)])
    linarith, by norm_num⟩

theorem normal_peaked : Peaked (fun z => ∫ u in Iic z, exp (-u ^ 2 / 2) / √(2 * π)) (fun z => exp (-z ^ 2 / 2) / √(2 * π)) (fun z => -z) :=
  ⟨normal_law, fun _ _ h => neg_lt_neg h, neg_zero⟩

variable {F g ψ : ℝ → ℝ} {μ μ' b : ℝ}

lemma Peaked.flip (h : Peaked F g ψ) : Peaked (fun z => 1 - F (-z)) (fun z => g (-z)) (fun z => -ψ (-z)) :=
  ⟨h.toLogConcaveLaw.flip, fun _ _ hxy => neg_lt_neg (h.strict (neg_lt_neg hxy)), by simp [h.mode]⟩

/-- Ages turned round: the law of `-z`. -/
lemma chanceIn_flip (F : ℝ → ℝ) (μ b : ℝ) (A B : EReal) : chanceIn (fun z => 1 - F (-z)) (-μ) b (-B) (-A) = chanceIn F μ b A B := by
  have e : ∀ v : EReal, failedBy (fun z => 1 - F (-z)) (-μ) b (-v) = 1 - failedBy F μ b v := by
    intro v
    induction v with
    | bot => simp
    | top => simp
    | coe v => rw [← EReal.coe_neg, failedBy_coe, failedBy_coe]; ring_nf
  rw [chanceIn, chanceIn, e, e]; ring

lemma chanceIn_add (F : ℝ → ℝ) (μ b : ℝ) (A B C : EReal) : chanceIn F μ b A B + chanceIn F μ b B C = chanceIn F μ b A C := by unfold chanceIn; ring

@[simp] lemma chanceIn_self (F : ℝ → ℝ) (μ b : ℝ) (A : EReal) : chanceIn F μ b A A = 0 := sub_self _

lemma chanceIn_nonneg (h : LogConcaveLaw F g ψ) (hb : 0 < b) {A B : EReal} (hAB : A ≤ B) : 0 ≤ chanceIn F μ b A B := sub_nonneg.2 (failedBy_mono' h hb hAB)

lemma chanceIn_le_one (h : LogConcaveLaw F g ψ) (A B : EReal) : chanceIn F μ b A B ≤ 1 := by
  have a : ∀ v, 0 ≤ failedBy F μ b v ∧ failedBy F μ b v ≤ 1 := by
    intro v
    induction v with
    | bot => simp
    | top => simp
    | coe v => exact ⟨(h.F_pos _).le, (h.F_lt_one _).le⟩
  have := (a A).1; have := (a B).2
  unfold chanceIn; linarith

/-! ## A shift of the law -/

/-- The density moved by `δ > 0`, against itself, falls. -/
lemma shift_ratio (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) {δ : ℝ} (hδ : 0 < δ) : StrictAnti fun z => g (z + δ) / g z := by
  have d : ∀ z, HasDerivAt (fun z => g (z + δ) / g z) (g (z + δ) / g z * (ψ (z + δ) - ψ z)) z := fun z => by
    refine (((h.slope (z + δ)).comp_add_const z δ).div (h.slope z) (h.pos z).ne').congr_deriv ?_
    have := (h.pos z).ne'
    field_simp
  refine strictAnti_of_deriv_neg fun z => ?_
  rw [(d z).deriv]
  exact mul_neg_of_pos_of_neg (div_pos (h.pos _) (h.pos _)) (sub_neg.2 (hs (by linarith)))

/-- With a greater predictor the stretch before an age gains more than the density there. -/
lemma shift_before (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hb : 0 < b) (hμ : μ < μ') {A : EReal} {B : ℝ} (hAB : A < B) :
    g (μ' + b * B) * chanceIn F μ b A B < g (μ + b * B) * chanceIn F μ' b A B := by
  set δ := μ' - μ with hδ
  have hδ0 : 0 < δ := sub_pos.2 hμ
  set Z := μ + b * B with hZ
  have hZ' : μ' + b * B = Z + δ := by rw [hZ, hδ]; ring
  set D : ℝ → ℝ := fun z => g Z * F (z + δ) - g (Z + δ) * F z with hD
  have d : ∀ z, HasDerivAt D (g Z * g (z + δ) - g (Z + δ) * g z) z := fun z =>
    (((h.density (z + δ)).comp_add_const z δ).const_mul _).sub ((h.density z).const_mul _)
  have up : StrictMonoOn D (Iic Z) := by
    refine strictMonoOn_of_deriv_pos (convex_Iic _) (fun z _ => (d z).continuousAt.continuousWithinAt) fun z hz => ?_
    rw [interior_Iic] at hz
    rw [(d z).deriv]
    have := shift_ratio h hs hδ0 hz
    simp only at this
    rw [div_lt_div_iff₀ (h.pos _) (h.pos _)] at this
    rw [sub_pos, mul_comm (g Z)]; exact this
  rw [hZ']
  induction A with
  | top => exact absurd hAB (not_lt.2 le_top)
  | coe a =>
    have ha : μ + b * a < Z := by have := mul_lt_mul_of_pos_left (EReal.coe_lt_coe_iff.1 hAB) hb; rw [hZ]; linarith
    have := up ha.le (le_refl Z) ha
    simp only [hD] at this
    simp only [chanceIn, failedBy_coe, hZ', ← hZ, show μ' + b * a = μ + b * a + δ by rw [hδ]; ring]
    linarith
  | bot =>
    have l0 : Tendsto D atBot (𝓝 (g Z * 0 - g (Z + δ) * 0)) :=
      ((h.low.comp (tendsto_atBot_add_const_right _ δ tendsto_id)).const_mul _).sub (h.low.const_mul _)
    have h1 : D (Z - 1) < D Z := up (by simp) (le_refl Z) (by linarith)
    have h0 : g Z * 0 - g (Z + δ) * 0 ≤ D (Z - 1) := le_of_tendsto l0 (eventually_atBot.2 ⟨Z - 1, fun z hz => up.monotoneOn (hz.trans (by simp)) (by simp) hz⟩)
    simp only [chanceIn, failedBy_coe, failedBy_bot, hZ', ← hZ, sub_zero]
    simp only [hD] at h0 h1
    linarith

/-- ... and the stretch after it less. -/
lemma shift_after (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hb : 0 < b) (hμ : μ < μ') {A : ℝ} {B : EReal} (hAB : A < B) :
    g (μ + b * A) * chanceIn F μ' b A B < g (μ' + b * A) * chanceIn F μ b A B := by
  have := shift_before (F := fun z => 1 - F (-z)) h.flip (fun x y hxy => neg_lt_neg (hs (neg_lt_neg hxy))) hb (neg_lt_neg hμ) (A := -B) (B := -A)
    (by rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff.2 hAB)
  rw [EReal.coe_neg, chanceIn_flip, chanceIn_flip] at this
  convert this using 3 <;> ring

/-- What a row adds when it is known to end inside its window, but not to start there, rises with the predictor. -/
lemma rises_with_predictor (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hb : 0 < b) (hμ : μ < μ') {row : LineRow} (hr : row.Legal) (h1 : ¬row.StartsInside) (h2 : row.EndsInside) :
    rowTerm F g row μ b < rowTerm F g row μ' b := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact absurd trivial h1
  | within A B =>
    obtain ⟨-, hl, hAB, hB⟩ := hr
    simp only [LineRow.StartsInside, LineRow.EndsInside] at h1 h2
    obtain rfl : l = A := le_antisymm hl (not_lt.1 h1)
    induction B with
    | bot => exact absurd hAB (not_lt.2 bot_le)
    | top => exact absurd h2 (not_lt.2 le_top)
    | coe B =>
      have a1 := shift_before h hs hb hμ hAB
      have a2 := shift_after h hs hb hμ h2
      have p1 : 0 < chanceIn F μ b l B := chanceIn_pos h hb hAB
      have p1' : 0 < chanceIn F μ' b l B := chanceIn_pos h hb hAB
      have p2 : 0 < chanceIn F μ b B r := chanceIn_pos h hb h2
      have p2' : 0 < chanceIn F μ' b B r := chanceIn_pos h hb h2
      have q := h.pos (μ + b * B); have q' := h.pos (μ' + b * B)
      show log (chanceIn F μ b l B) - log (chanceIn F μ b l r) < log (chanceIn F μ' b l B) - log (chanceIn F μ' b l r)
      rw [← chanceIn_add F μ b l B r, ← chanceIn_add F μ' b l B r, ← log_div p1.ne' (by positivity), ← log_div p1'.ne' (by positivity)]
      refine log_lt_log (by positivity) ?_
      rw [div_lt_div_iff₀ (by positivity) (by positivity)]
      -- `P Q' < P' Q`
      have k : chanceIn F μ b l B * chanceIn F μ' b B r < chanceIn F μ' b l B * chanceIn F μ b B r := by
        have m := mul_lt_mul'' a1 a2 (by positivity) (by positivity)
        have : 0 < g (μ' + b * B) * g (μ + b * B) := by positivity
        by_contra hn
        have := mul_le_mul_of_nonneg_left (not_lt.1 hn) this.le
        nlinarith
      nlinarith

/-- What a row adds when it is known to start inside its window, but not to end there, falls with it. (An exact failure at the end of its window is such a row.) -/
lemma falls_with_predictor (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hb : 0 < b) (hμ : μ < μ') {row : LineRow} (hr : row.Legal) (h1 : row.StartsInside) (h2 : ¬row.EndsInside) :
    rowTerm F g row μ' b < rowTerm F g row μ b := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y =>
    obtain ⟨-, hl, hy⟩ := hr
    simp only [LineRow.EndsInside] at h2
    obtain rfl : (y : EReal) = r := le_antisymm hy (not_lt.1 h2)
    have a1 := shift_before h hs hb hμ hl
    have p1 : 0 < chanceIn F μ b l y := chanceIn_pos h hb hl
    have p1' : 0 < chanceIn F μ' b l y := chanceIn_pos h hb hl
    have q := h.pos (μ + b * y); have q' := h.pos (μ' + b * y)
    show log (b * g (μ' + b * y)) - log (chanceIn F μ' b l y) < log (b * g (μ + b * y)) - log (chanceIn F μ b l y)
    rw [← log_div (by positivity) p1'.ne', ← log_div (by positivity) p1.ne']
    refine log_lt_log (by positivity) ?_
    rw [div_lt_div_iff₀ p1' p1]
    nlinarith
  | within A B =>
    have := rises_with_predictor (F := fun z => 1 - F (-z)) h.flip (fun x y hxy => neg_lt_neg (hs (neg_lt_neg hxy))) hb (neg_lt_neg hμ) (row := ⟨.within (-B) (-A), -r, -l, n⟩)
      ⟨hr.1, EReal.neg_le_neg_iff.2 hr.2.2.2, EReal.neg_lt_neg_iff.2 hr.2.2.1, EReal.neg_le_neg_iff.2 hr.2.1⟩
      (fun hh => h2 (EReal.neg_lt_neg_iff.1 hh)) (EReal.neg_lt_neg_iff.2 h1)
    simpa only [rowTerm, chanceIn_flip] using this

section rows
variable {ι : Type*} [Fintype ι] {p : ℕ} {rows : ι → LineRow} {x : ι → Fin p → ℝ}

/-- The way of Theorem 6 (b): no mix `κ` of the covariates may push a unit against what is known of it. (With the page: `x'κ ≤ 0` for a row that starts inside its window, `≥ 0` for
one that ends inside.) -/
def OneWay (rows : ι → LineRow) (x : ι → Fin p → ℝ) (κ : Fin p → ℝ) : Prop :=
  ∀ i, ((rows i).StartsInside → x i ⬝ᵥ κ ≤ 0) ∧ ((rows i).EndsInside → 0 ≤ x i ⬝ᵥ κ)

/-- **Theorem 6 (b)** of truncated_regressions.rst, with what its proof finds: if some mix of the covariates pushes no unit against what is known of it, and is not 0 for every
row, then along it the log-likelihood rises for ever, from any parameter value and with the shape `b` as it is. -/
theorem rises_along (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) {κ : Fin p → ℝ} (hκ : OneWay rows x κ)
    (hne : ∃ i, x i ⬝ᵥ κ ≠ 0) (k : Fin p → ℝ) (hb : 0 < b) : StrictMono fun u : ℝ => lawLik F g rows x (k + u • κ, b) := by
  intro u v huv
  have each : ∀ i, (x i ⬝ᵥ κ = 0 → rowTerm F g (rows i) (x i ⬝ᵥ (k + u • κ)) b = rowTerm F g (rows i) (x i ⬝ᵥ (k + v • κ)) b) ∧
      (x i ⬝ᵥ κ ≠ 0 → rowTerm F g (rows i) (x i ⬝ᵥ (k + u • κ)) b < rowTerm F g (rows i) (x i ⬝ᵥ (k + v • κ)) b) := by
    intro i
    simp only [dotProduct_add, dotProduct_smul, smul_eq_mul]
    refine ⟨fun e => by rw [e]; simp, fun e => ?_⟩
    rcases lt_or_gt_of_ne e with e | e
    · refine falls_with_predictor h hs hb (by nlinarith) (hr i) ?_ fun hh => absurd ((hκ i).2 hh) (not_le.2 e)
      by_contra hn
      have : (rows i).EndsInside := by
        have a := hsay i; revert a hn
        cases h : (rows i).seen <;> simp only [LineRow.Says, LineRow.StartsInside, LineRow.EndsInside, h] <;> tauto
      exact absurd ((hκ i).2 this) (not_le.2 e)
    · have ns : ¬(rows i).StartsInside := fun hh => absurd ((hκ i).1 hh) (not_le.2 e)
      refine rises_with_predictor h hs hb (by nlinarith) (hr i) ns ?_
      have a := hsay i; revert a ns
      cases h : (rows i).seen <;> simp only [LineRow.Says, LineRow.StartsInside, LineRow.EndsInside, h] <;> tauto
  obtain ⟨i0, h0⟩ := hne
  refine Finset.sum_lt_sum (fun i _ => ?_) ⟨i0, Finset.mem_univ _, mul_lt_mul_of_pos_left ((each i0).2 h0) (hr i0).1⟩
  by_cases e : x i ⬝ᵥ κ = 0
  · exact (congrArg _ ((each i).1 e)).le
  · exact (mul_lt_mul_of_pos_left ((each i).2 e) (hr i).1).le

/-- The best answers: the highest points of the log-likelihood over all `k` and all `b > 0`. -/
def IsBest (F g : ℝ → ℝ) (rows : ι → LineRow) (x : ι → Fin p → ℝ) (θ : (Fin p → ℝ) × ℝ) : Prop := 0 < θ.2 ∧ ∀ θ' : (Fin p → ℝ) × ℝ, 0 < θ'.2 → lawLik F g rows x θ' ≤ lawLik F g rows x θ

/-- **Theorem 6 (b)** of truncated_regressions.rst: then there is no best answer. -/
theorem none_if_one_way (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) {κ : Fin p → ℝ} (hκ : OneWay rows x κ)
    (hne : ∃ i, x i ⬝ᵥ κ ≠ 0) : ¬∃ θ, IsBest F g rows x θ := by
  rintro ⟨⟨k, b⟩, hb, best⟩
  have := rises_along h hs hr hsay hκ hne k hb (zero_lt_one' ℝ)
  simp only [zero_smul, add_zero] at this
  exact absurd (best (k + (1 : ℝ) • κ, b) hb) (not_le.2 this)

/-! ## A rule -/

/-- The time `t` agrees with the row: it is not before the start of what is known, if that is inside the window, nor after the end, if that is. -/
def Agrees (row : LineRow) (t : ℝ) : Prop :=
  match row.seen with
  | .at y => y ≤ t ∧ ((y : EReal) < row.r → t ≤ y)
  | .within A B => (row.l < A → A ≤ t) ∧ (B < row.r → (t : EReal) ≤ B)

/-- The same with room on both sides; for ranges. -/
def AgreesLoosely (row : LineRow) (t : ℝ) : Prop :=
  match row.seen with
  | .at _ => False
  | .within A B => (row.l < A → A < t) ∧ (B < row.r → (t : EReal) < B)

/-- Some rule, a time that is linear in the covariates, explains every row. -/
def RuleExplains (rows : ι → LineRow) (x : ι → Fin p → ℝ) (γ : Fin p → ℝ) : Prop := ∀ i, Agrees (rows i) (x i ⬝ᵥ γ)

/-- **An exact failure that the time agrees with** adds at least `log b` and a constant, where the law is highest at that time. -/
lemma exact_grows (h : Peaked F g ψ) {row : LineRow} (hr : row.Legal) {y t : ℝ} (hy : row.seen = .at y) (ht : Agrees row t) (hb : 0 < b) :
    log b + log (g 0) ≤ rowTerm F g row (-(b * t)) b := by
  obtain ⟨seen, l, r, n⟩ := row
  subst hy
  obtain ⟨-, hl, hyr⟩ := hr
  simp only at hl hyr
  obtain ⟨h1, h2⟩ := ht
  simp only at h1 h2
  show _ ≤ log (b * g (-(b * t) + b * y)) - log (chanceIn F (-(b * t)) b l r)
  have p1 : 0 < chanceIn F (-(b * t)) b l r := chanceIn_pos h.toLogConcaveLaw hb (hl.trans_le hyr)
  have g0 := h.pos 0
  rw [← log_mul hb.ne' g0.ne', ← log_div (mul_pos hb (h.pos _)).ne' p1.ne']
  refine log_le_log (mul_pos hb g0) ?_
  rw [le_div_iff₀ p1, mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ hb.le
  rcases hyr.eq_or_lt with e | e
  · -- at the end of its window
    set z := -(b * t) + b * y with hz
    have hz0 : z ≤ 0 := by have := mul_le_mul_of_nonneg_left h1 hb.le; rw [hz]; linarith
    have anti : Antitone fun z => g z / F z := antitone_of_deriv_nonpos (fun z => (h.hasDeriv_log_below z).2.differentiableAt) fun z => by
      rw [(h.hasDeriv_log_below z).2.deriv]
      exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (h.pos z).le (by linarith [(h.below z).1])) (sq_nonneg _)
    have a1 := anti hz0
    simp only at a1
    have a2 : g 0 ≤ g 0 / F 0 := by rw [le_div_iff₀ (h.F_pos 0)]; nlinarith [h.F_lt_one 0]
    have a3 : g 0 * F z ≤ g z := (le_div_iff₀ (h.F_pos z)).1 (a2.trans a1)
    have a4 : chanceIn F (-(b * t)) b l r ≤ F z := by
      rw [← e]
      have : 0 ≤ failedBy F (-(b * t)) b l := by
        have := chanceIn_nonneg (μ := -(b * t)) h.toLogConcaveLaw hb (bot_le (a := l)); simpa [chanceIn] using this
      simp only [chanceIn, failedBy_coe, ← hz]; linarith
    exact (mul_le_mul_of_nonneg_left a4 g0.le).trans a3
  · have : t = y := le_antisymm (h2 e) h1
    rw [this, neg_add_cancel]
    exact mul_le_of_le_one_right g0.le (chanceIn_le_one h.toLogConcaveLaw _ _)

/-- **What is after an end that is later than the time** has a share that goes to 0 as the shape grows. -/
lemma after_vanishes (h : Peaked F g ψ) {l : EReal} {t B : ℝ} (hl : l < B) (ht : t < B) {ε : ℝ} (hε : 0 < ε) (r : EReal) :
    ∀ᶠ b : ℝ in atTop, chanceIn F (-(b * t)) b B r ≤ ε * chanceIn F (-(b * t)) b l B := by
  obtain ⟨c, hc1, hc2⟩ : ∃ c : ℝ, max l t < c ∧ (c : EReal) < B := EReal.lt_iff_exists_real_btwn.1 (max_lt hl (EReal.coe_lt_coe_iff.2 ht))
  have hlc : l < c := (le_max_left _ _).trans_lt hc1
  have htc : t < c := EReal.coe_lt_coe_iff.1 ((le_max_right _ _).trans_lt hc1)
  have hcB : c < B := EReal.coe_lt_coe_iff.1 hc2
  have m0 : ψ 1 < 0 := h.mode ▸ h.strict zero_lt_one
  have t1 : Tendsto (fun b : ℝ => b * (B - t)) atTop atTop := tendsto_id.atTop_mul_const (sub_pos.2 ht)
  have t2 : Tendsto (fun b : ℝ => b * (ε * (B - c) * -ψ 1)) atTop atTop := tendsto_id.atTop_mul_const (mul_pos (mul_pos hε (sub_pos.2 hcB)) (neg_pos.2 m0))
  filter_upwards [t1.eventually_ge_atTop 1, t2.eventually_ge_atTop 1, eventually_gt_atTop 0] with b h1 h2 hb
  set zB := -(b * t) + b * B with hzB
  set zc := -(b * t) + b * c with hzc
  have hz1 : 1 ≤ zB := by rw [hzB]; linarith
  have hc0 : 0 < zc := by have := mul_lt_mul_of_pos_left htc hb; rw [hzc]; linarith
  have hcz : zc < zB := by have := mul_lt_mul_of_pos_left hcB hb; rw [hzc, hzB]; linarith
  -- above: the chance after `B`
  have u1 : chanceIn F (-(b * t)) b B r ≤ 1 - F zB := by
    have := chanceIn_nonneg (μ := -(b * t)) h.toLogConcaveLaw hb (le_top (a := r))
    simp only [chanceIn, failedBy_top, failedBy_coe] at this ⊢; linarith
  have u2 : -ψ zB * (1 - F zB) ≤ g zB := by have := (h.toLogConcaveLaw.flip.below (-zB)).1; simpa using this
  have u3 : -ψ 1 ≤ -ψ zB := neg_le_neg (h.falls hz1)
  have f1 := h.F_lt_one zB
  have u4 : -ψ 1 * (1 - F zB) ≤ g zB := (mul_le_mul_of_nonneg_right u3 (by linarith)).trans u2
  -- below: the chance from `c` to `B`
  have v1 : F zB - F zc ≤ chanceIn F (-(b * t)) b l B := by
    have := chanceIn_nonneg (μ := -(b * t)) h.toLogConcaveLaw hb hlc.le
    simp only [chanceIn, failedBy_coe, ← hzB, ← hzc] at this ⊢; linarith
  obtain ⟨ξ, hξ, e⟩ := exists_hasDerivAt_eq_slope F g hcz (fun z _ => (h.density z).continuousAt.continuousWithinAt) fun z _ => h.density z
  have gf : g zB ≤ g ξ := by
    have anti : AntitoneOn g (Ici 0) := antitoneOn_of_deriv_nonpos (convex_Ici 0) (fun z _ => (h.slope z).continuousAt.continuousWithinAt)
      (fun z _ => (h.slope z).differentiableAt.differentiableWithinAt) fun z hz => by
        rw [interior_Ici] at hz
        rw [(h.slope z).deriv]
        exact mul_nonpos_of_nonneg_of_nonpos (h.pos z).le (h.mode ▸ h.falls (mem_Ioi.1 hz).le)
    exact anti (hc0.trans hξ.1).le (by linarith [hξ.1, hξ.2] : (0 : ℝ) ≤ zB) hξ.2.le
  have v2 : g zB * (b * (B - c)) ≤ F zB - F zc := by
    have e2 : F zB - F zc = g ξ * (zB - zc) := by rw [e]; field_simp [(sub_pos.2 hcz).ne']
    rw [e2, show zB - zc = b * (B - c) by rw [hzB, hzc]; ring]
    exact mul_le_mul_of_nonneg_right gf (mul_pos hb (sub_pos.2 hcB)).le
  refine u1.trans (le_trans ?_ (mul_le_mul_of_nonneg_left (v2.trans v1) hε.le))
  have gp := h.pos zB
  have : (1 - F zB) * -ψ 1 ≤ ε * (g zB * (b * (B - c))) * -ψ 1 := by nlinarith
  exact le_of_mul_le_mul_right this (neg_pos.2 m0)

/-- ... and what is before a start that is sooner. -/
lemma before_vanishes (h : Peaked F g ψ) {r : EReal} {t A : ℝ} (hr : (A : EReal) < r) (ht : A < t) {ε : ℝ} (hε : 0 < ε) (l : EReal) :
    ∀ᶠ b : ℝ in atTop, chanceIn F (-(b * t)) b l A ≤ ε * chanceIn F (-(b * t)) b A r := by
  have := after_vanishes h.flip (l := -r) (B := -A) (t := -t) (by rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff.2 hr) (neg_lt_neg ht) hε (-l)
  filter_upwards [this] with b hb
  rw [show -(b * -t) = -(-(b * t)) by ring, EReal.coe_neg, chanceIn_flip, chanceIn_flip] at hb
  exact hb

/-- **A range that the time agrees with, with room, adds a number that goes to 0.** -/
lemma range_vanishes (h : Peaked F g ψ) {row : LineRow} (hr : row.Legal) {t : ℝ} (ht : AgreesLoosely row t) : Tendsto (fun b : ℝ => rowTerm F g row (-(b * t)) b) atTop (𝓝 0) := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact ht.elim
  | within A B =>
    obtain ⟨-, hl, hAB, hB⟩ := hr
    obtain ⟨h1, h2⟩ := ht
    simp only at hl hAB hB h1 h2
    have hlr : l < r := hl.trans_lt (hAB.trans_le hB)
    -- the share goes to 1
    have key : ∀ ε > 0, ∀ᶠ b : ℝ in atTop, 0 < b ∧ (1 - 2 * ε) * chanceIn F (-(b * t)) b l r ≤ chanceIn F (-(b * t)) b A B := by
      intro ε hε
      have e1 : ∀ᶠ b : ℝ in atTop, chanceIn F (-(b * t)) b l A ≤ ε * chanceIn F (-(b * t)) b l r := by
        rcases hl.eq_or_lt with e | e
        · filter_upwards [eventually_gt_atTop 0] with b hb
          rw [e, chanceIn_self]; exact mul_nonneg hε.le (chanceIn_nonneg h.toLogConcaveLaw hb (e ▸ hlr.le))
        · have a := h1 e
          induction A with
          | bot => exact absurd e (not_lt.2 bot_le)
          | top => exact absurd a (not_lt.2 le_top)
          | coe A =>
            filter_upwards [before_vanishes h (hAB.trans_le hB) (EReal.coe_lt_coe_iff.1 a) hε l, eventually_gt_atTop 0] with b hb hb0
            refine hb.trans (mul_le_mul_of_nonneg_left ?_ hε.le)
            have := chanceIn_nonneg (μ := -(b * t)) h.toLogConcaveLaw hb0 hl
            linarith [chanceIn_add F (-(b * t)) b l A r]
      have e2 : ∀ᶠ b : ℝ in atTop, chanceIn F (-(b * t)) b B r ≤ ε * chanceIn F (-(b * t)) b l r := by
        rcases hB.eq_or_lt with e | e
        · filter_upwards [eventually_gt_atTop 0] with b hb
          rw [e, chanceIn_self]; exact mul_nonneg hε.le (chanceIn_nonneg h.toLogConcaveLaw hb hlr.le)
        · have a := h2 e
          induction B with
          | bot => exact absurd a (not_lt.2 bot_le)
          | top => exact absurd e (not_lt.2 le_top)
          | coe B =>
            filter_upwards [after_vanishes h (hl.trans_lt hAB) (EReal.coe_lt_coe_iff.1 a) hε r, eventually_gt_atTop 0] with b hb hb0
            refine hb.trans (mul_le_mul_of_nonneg_left ?_ hε.le)
            have := chanceIn_nonneg (μ := -(b * t)) h.toLogConcaveLaw hb0 hB
            linarith [chanceIn_add F (-(b * t)) b l B r]
      filter_upwards [e1, e2, eventually_gt_atTop 0] with b a1 a2 hb
      refine ⟨hb, ?_⟩
      linarith [chanceIn_add F (-(b * t)) b l A B, chanceIn_add F (-(b * t)) b l B r]
    have share : Tendsto (fun b : ℝ => chanceIn F (-(b * t)) b A B / chanceIn F (-(b * t)) b l r) atTop (𝓝 1) := by
      rw [Metric.tendsto_nhds]
      intro ε hε
      filter_upwards [key (ε / 4) (by positivity)] with b hb
      have p := chanceIn_pos (μ := -(b * t)) h.toLogConcaveLaw hb.1 hlr
      have up : chanceIn F (-(b * t)) b A B / chanceIn F (-(b * t)) b l r ≤ 1 := by
        rw [div_le_one p]
        linarith [chanceIn_add F (-(b * t)) b l A B, chanceIn_add F (-(b * t)) b l B r, chanceIn_nonneg (μ := -(b * t)) h.toLogConcaveLaw hb.1 hl,
          chanceIn_nonneg (μ := -(b * t)) h.toLogConcaveLaw hb.1 hB]
      have lo : 1 - 2 * (ε / 4) ≤ chanceIn F (-(b * t)) b A B / chanceIn F (-(b * t)) b l r := (le_div_iff₀ p).2 hb.2
      rw [Real.dist_eq, abs_lt]; constructor <;> linarith
    have := (continuousAt_log one_ne_zero).tendsto.comp share
    rw [log_one] at this
    refine this.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with b hb
    exact log_div (chanceIn_pos h.toLogConcaveLaw hb hAB).ne' (chanceIn_pos h.toLogConcaveLaw hb hlr).ne'

/-- **A range that the time agrees with** adds no less than some number, for every large shape. -/
lemma range_bounded (h : Peaked F g ψ) {row : LineRow} (hr : row.Legal) {A B : EReal} (hAB : row.seen = .within A B) {t : ℝ} (ht : Agrees row t) :
    ∃ C : ℝ, ∀ᶠ b : ℝ in atTop, C ≤ rowTerm F g row (-(b * t)) b := by
  by_cases hloose : AgreesLoosely row t
  · exact ⟨-1, (range_vanishes h hr hloose).eventually (eventually_ge_nhds (by norm_num))⟩
  obtain ⟨seen, l, r, n⟩ := row
  subst hAB
  obtain ⟨-, hl, hAB, hB⟩ := hr
  simp only at hl hAB hB
  have hlr : l < r := hl.trans_lt (hAB.trans_le hB)
  -- a chance that stays above a number
  have done : ∀ c : ℝ, 0 < c → (∀ᶠ b : ℝ in atTop, 0 < b ∧ c ≤ chanceIn F (-(b * t)) b A B) → ∃ C : ℝ, ∀ᶠ b : ℝ in atTop, C ≤ rowTerm F g ⟨.within A B, l, r, n⟩ (-(b * t)) b := by
    intro c hc hev
    refine ⟨log c, ?_⟩
    filter_upwards [hev] with b hb
    show _ ≤ log (chanceIn F (-(b * t)) b A B) - log (chanceIn F (-(b * t)) b l r)
    have a := log_le_log hc hb.2
    have b' := log_nonpos (chanceIn_pos (μ := -(b * t)) h.toLogConcaveLaw hb.1 hlr).le (chanceIn_le_one h.toLogConcaveLaw (μ := -(b * t)) (b := b) l r)
    linarith
  have big : ∀ {u : ℝ}, 0 < u → ∀ᶠ b : ℝ in atTop, 0 < b ∧ 1 ≤ b * u := fun hu =>
    (eventually_gt_atTop 0).and ((tendsto_id.atTop_mul_const hu).eventually_ge_atTop 1)
  have right : (t : EReal) < B → A ≤ t → ∃ C : ℝ, ∀ᶠ b : ℝ in atTop, C ≤ rowTerm F g ⟨.within A B, l, r, n⟩ (-(b * t)) b := by
    intro h1 h2
    obtain ⟨B', hB1, hB2⟩ := EReal.lt_iff_exists_real_btwn.1 h1
    refine done (F 1 - F 0) (sub_pos.2 (h.strictMono zero_lt_one)) ?_
    filter_upwards [big (sub_pos.2 (EReal.coe_lt_coe_iff.1 hB1))] with b hb
    refine ⟨hb.1, ?_⟩
    have a1 := failedBy_mono' (μ := -(b * t)) h.toLogConcaveLaw hb.1 h2
    have a2 := failedBy_mono' (μ := -(b * t)) h.toLogConcaveLaw hb.1 hB2.le
    have a3 : F 1 ≤ F (-(b * t) + b * B') := h.strictMono.monotone (by linarith [hb.2])
    simp only [failedBy_coe, neg_add_cancel] at a1 a2
    unfold chanceIn; linarith
  have left : A < t → (t : EReal) ≤ B → ∃ C : ℝ, ∀ᶠ b : ℝ in atTop, C ≤ rowTerm F g ⟨.within A B, l, r, n⟩ (-(b * t)) b := by
    intro h1 h2
    obtain ⟨A', hA1, hA2⟩ := EReal.lt_iff_exists_real_btwn.1 h1
    refine done (F 0 - F (-1)) (sub_pos.2 (h.strictMono (by norm_num))) ?_
    filter_upwards [big (sub_pos.2 (EReal.coe_lt_coe_iff.1 hA2))] with b hb
    refine ⟨hb.1, ?_⟩
    have a1 := failedBy_mono' (μ := -(b * t)) h.toLogConcaveLaw hb.1 h2
    have a2 := failedBy_mono' (μ := -(b * t)) h.toLogConcaveLaw hb.1 hA1.le
    have a3 : F (-(b * t) + b * A') ≤ F (-1) := h.strictMono.monotone (by linarith [hb.2])
    simp only [failedBy_coe, neg_add_cancel] at a1 a2
    unfold chanceIn; linarith
  obtain ⟨h1, h2⟩ := ht
  simp only [AgreesLoosely, not_and_or, Classical.not_imp, not_lt] at h1 h2 hloose
  rcases hloose with ⟨a, a'⟩ | ⟨a, a'⟩
  · have e : A = t := le_antisymm (h1 a) a'
    exact right (e ▸ hAB) e.le
  · have e : (t : EReal) = B := le_antisymm (h2 a) a'
    exact left (e ▸ hAB) e.le

omit [Fintype ι] in
lemma rule_point (x : ι → Fin p → ℝ) (γ : Fin p → ℝ) (b : ℝ) (i : ι) : x i ⬝ᵥ (-(b • γ)) = -(b * (x i ⬝ᵥ γ)) := by simp [dotProduct_neg, dotProduct_smul]

/-- **Theorem 6 (a)** of truncated_regressions.rst, its first half. If some rule explains every row, and some row is an exact failure, the log-likelihood has no upper limit: it
grows without end along `k = -b γ`, `b → ∞`. -/
theorem no_limit_if_rule (h : Peaked F g ψ) (hr : ∀ i, (rows i).Legal) {γ : Fin p → ℝ} (hγ : RuleExplains rows x γ) (hex : ∃ i y, (rows i).seen = .at y) :
    Tendsto (fun b : ℝ => lawLik F g rows x (-(b • γ), b)) atTop atTop ∧ ¬∃ θ, IsBest F g rows x θ := by
  classical
  obtain ⟨i0, y0, h0⟩ := hex
  have low : ∀ i, ∃ C : ℝ, ∀ᶠ b : ℝ in atTop, C ≤ rowTerm F g (rows i) (-(b * (x i ⬝ᵥ γ))) b := by
    intro i
    cases e : (rows i).seen with
    | «at» y =>
      refine ⟨log (g 0), ?_⟩
      filter_upwards [eventually_ge_atTop 1] with b hb
      have := exact_grows h (hr i) e (hγ i) (lt_of_lt_of_le zero_lt_one hb)
      linarith [log_nonneg hb]
    | within A B => exact range_bounded h (hr i) e (hγ i)
  choose C hC using low
  have up : Tendsto (fun b : ℝ => (rows i0).n * (log b + log (g 0)) + ∑ i ∈ Finset.univ.erase i0, (rows i).n * C i) atTop atTop :=
    tendsto_atTop_add_const_right _ _ ((tendsto_atTop_add_const_right _ _ tendsto_log_atTop).const_mul_atTop (hr i0).1)
  have main : Tendsto (fun b : ℝ => lawLik F g rows x (-(b • γ), b)) atTop atTop := by
    refine tendsto_atTop_mono' _ ?_ up
    filter_upwards [eventually_all.2 hC, eventually_gt_atTop 0] with b hb hb0
    show _ ≤ ∑ i, (rows i).n * rowTerm F g (rows i) (x i ⬝ᵥ (-(b • γ))) b
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i0)]
    simp only [rule_point]
    refine add_le_add (mul_le_mul_of_nonneg_left (exact_grows h (hr i0) h0 (hγ i0) hb0) (hr i0).1.le) ?_
    exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hb i) (hr i).1.le
  refine ⟨main, ?_⟩
  rintro ⟨θ, -, best⟩
  obtain ⟨b, h1, h2⟩ := ((main.eventually_gt_atTop (lawLik F g rows x θ)).and (eventually_gt_atTop 0)).exists
  exact absurd (best _ h2) (not_le.2 h1)

/-- A range that says something adds less than 0. -/
lemma range_adds_less (h : LogConcaveLaw F g ψ) {row : LineRow} (hr : row.Legal) (hsay : row.Says) {A B : EReal} (hs : row.seen = .within A B) (hb : 0 < b) (μ : ℝ) :
    rowTerm F g row μ b < 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  subst hs
  obtain ⟨-, hl, hAB, hB⟩ := hr
  simp only [LineRow.Says] at hl hAB hB hsay
  have a := chanceIn_pos (μ := μ) h hb hAB
  have s1 := chanceIn_add F μ b l A B
  have s2 := chanceIn_add F μ b l B r
  have n1 := chanceIn_nonneg (μ := μ) h hb hl
  have n2 := chanceIn_nonneg (μ := μ) h hb hB
  have c : chanceIn F μ b A B < chanceIn F μ b l r := by
    rcases hsay with e | e
    · linarith [chanceIn_pos (μ := μ) h hb e]
    · linarith [chanceIn_pos (μ := μ) h hb e]
  have := log_lt_log a c
  show log (chanceIn F μ b A B) - log (chanceIn F μ b l r) < 0
  linarith

/-- **Theorem 6 (a)**, its second half. If some rule explains every row with room at each end that is inside a window, and no failure has a known age, the log-likelihood comes as near
to 0 as one likes, and is below 0 at every parameter value: there is no best answer. -/
theorem none_if_rule_with_room [Nonempty ι] (h : Peaked F g ψ) (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) {γ : Fin p → ℝ} (hγ : ∀ i, AgreesLoosely (rows i) (x i ⬝ᵥ γ)) :
    Tendsto (fun b : ℝ => lawLik F g rows x (-(b • γ), b)) atTop (𝓝 0) ∧ (∀ θ : (Fin p → ℝ) × ℝ, 0 < θ.2 → lawLik F g rows x θ < 0) ∧ ¬∃ θ, IsBest F g rows x θ := by
  have main : Tendsto (fun b : ℝ => lawLik F g rows x (-(b • γ), b)) atTop (𝓝 0) := by
    have := tendsto_finsetSum Finset.univ fun i _ => (range_vanishes h (hr i) (hγ i)).const_mul (rows i).n
    simp only [mul_zero, Finset.sum_const_zero] at this
    refine this.congr fun b => ?_
    show _ = ∑ i, (rows i).n * rowTerm F g (rows i) (x i ⬝ᵥ (-(b • γ))) b
    simp only [rule_point]
  have neg : ∀ θ : (Fin p → ℝ) × ℝ, 0 < θ.2 → lawLik F g rows x θ < 0 := by
    intro θ hθ
    refine Finset.sum_neg (fun i _ => mul_neg_of_pos_of_neg (hr i).1 ?_) Finset.univ_nonempty
    cases e : (rows i).seen with
    | «at» y => have := hγ i; rw [AgreesLoosely, e] at this; exact this.elim
    | within A B => exact range_adds_less h.toLogConcaveLaw (hr i) (hsay i) e hθ _
  refine ⟨main, neg, ?_⟩
  rintro ⟨θ, h0, best⟩
  obtain ⟨b, h1, h2⟩ := ((main.eventually (lt_mem_nhds (neg θ h0))).and (eventually_gt_atTop 0)).exists
  exact absurd (best _ h2) (not_le.2 h1)

end rows

#print axioms none_if_one_way
#print axioms no_limit_if_rule
#print axioms none_if_rule_with_room

end Surpyval.TruncatedRegressions
