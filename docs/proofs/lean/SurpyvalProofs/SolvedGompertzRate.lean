import SurpyvalProofs.SolvedGompertzRight
import SurpyvalProofs.SolvedManyPeaksZero

/-!
# What a better rate adds, for a Gompertz

Lemma 1 (d) of `docs/proofs/solved_gompertz.rst`: Lemmas 3 and 4 of the first page (`solved_many_peaks.rst`) for shapes anywhere on the line. At one shape a Gompertz is a Weibull with the shape 1 on
the ages `flat b`, so they are taken from there.

* `gomp_row_bend_least`: Lemma 4 (a). `gomp_better_rate_adds`: that its sum serves as `μ`. `gomp_steps_gain`: Lemma 4 (b).
* `gomp_limit_at_zero`, `gomp_limit_not_above`: Lemma 3 (a). `gomp_rate_zero_ceiling`: Lemma 3 (b). `gomp_slope_at_zero`: the slope at a rate of 0.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzRate

open SolvedGompertzCurve SolvedGompertzRight SolvedManyPeaksRows SolvedManyPeaksBend SolvedManyPeaksBest SolvedManyPeaksCeiling SolvedManyPeaksRate SolvedManyPeaksZero SolvedManyPeaksFar

variable {rows : List Row} {row : Row} {b k : ℝ}

lemma map_coe {f : ℝ → ℝ} {q : WithTop ℝ} {y : ℝ} (h : q.map f = y) : ∃ x : ℝ, q = x ∧ f x = y := by
  induction q with
  | top => exact absurd h (WithTop.coe_ne_top).symm
  | coe x => exact ⟨x, rfl, WithTop.coe_injective h⟩

/-! ## Lemma 4 -/

lemma flat_top (b : ℝ) (row : Row) : (flat b row).r = ⊤ ↔ row.r = ⊤ := by
  change row.r.map _ = ⊤ ↔ _
  cases row.r with
  | top => simp
  | coe r => simp

lemma flat_least (h : row.Legal) (b f most least : ℝ) : Row.leastBend (flat b row) f most least = Row.leastBend row f most least := by
  obtain ⟨e₁, e₂, -, -, -, -⟩ := flat_parts h b
  unfold Row.leastBend
  simp only [e₁, e₂, flat_top]

lemma flat_bends (h : row.Legal) (b k : ℝ) : (flat b row).bendsInRate 1 k = row.gBendsInRate b k := by
  obtain ⟨-, -, hla, hag, -, -⟩ := row.parts h
  obtain ⟨e₁, e₂, e₃, e₄, e₅, e₆⟩ := flat_parts h b
  unfold Row.bendsInRate Row.gBendsInRate
  rw [e₁, e₂, e₃, e₄, e₅, e₆, onEnd_map, onEnd_map]
  simp only [hazSize_one, sub_zero]
  have : onEnd (fun q => 1 - chiOf (k * (ageSize row.l q b - ageSize row.l row.aliveAt b))) row.goneBy = onEnd (fun q => 1 - chiOf (k * ageSize row.aliveAt q b)) row.goneBy :=
    onEnd_same fun q hq => by rw [ageSize_add hla (WithTop.coe_lt_coe.mp (hq ▸ hag)).le, add_sub_cancel_left]
  rw [this]

lemma flat_found (h : row.Legal) (b : ℝ) : Row.Found (flat b row) ↔ Row.Found row := by
  obtain ⟨-, e₂, -, -, -, e₆⟩ := flat_parts h b
  unfold Row.Found
  rw [e₂, e₆]
  refine or_congr_right (not_congr ?_)
  cases row.goneBy with
  | top => simp
  | coe r => simp

/-- **Lemma 4 (a)** of the first page for a Gompertz: each row known to have failed adds at least `Row.leastBend` to minus the second slope in the rate over that of the line, and that is not below 0. -/
theorem gomp_row_bend_least (h : row.Legal) (hf : Row.Found row) (b : ℝ) (hk : 0 < k) {f x most least : ℝ} (hx : 0 < x) (hxf : |x - 1| ≤ f)
    (hmost : ∀ q : ℝ, row.goneBy = q → k * ageSize row.aliveAt q b ≤ most) (hleast : ∀ r : ℝ, row.r = r → 0 < least ∧ least ≤ k * ageSize row.l r b) :
    0 ≤ Row.leastBend row f most least ∧ Row.leastBend row f most least ≤ row.gBendsInRate b (x * k) / x ^ 2 := by
  obtain ⟨-, -, hla, hag, -, -⟩ := row.parts h
  obtain ⟨-, -, e₃, e₄, e₅, e₆⟩ := flat_parts h b
  have := row_bend_least (b := 1) (k := k) (flat_legal h b) ((flat_found h b).mpr hf) one_pos hk hx hxf (most := most) (least := least) (fun q hq => ?_) (fun r hr => ?_)
  · rwa [flat_least h, flat_bends h] at this
  · rw [e₆] at hq
    obtain ⟨q', hq', rfl⟩ := map_coe hq
    rw [e₄, hazSize_one, ageSize_add hla (WithTop.coe_lt_coe.mp (hq' ▸ hag)).le, add_sub_cancel_left]
    exact hmost q' hq'
  · rw [e₅] at hr
    obtain ⟨r', hr', rfl⟩ := map_coe hr
    rw [e₃, hazSize_one, sub_zero]
    exact hleast r' hr'

lemma gomp_conc (h : ∀ row ∈ rows, row.Legal) (b : ℝ) (hk : 0 < k) : ConcaveOn ℝ (Ioi 0) fun x => sumRows rows fun row => row.gValue b (x * k) := by
  have d₁ : ∀ x, 0 < x → HasDerivAt (fun x => sumRows rows fun row => row.gValue b (x * k)) (sumRows rows fun row => row.gRate b (x * k) / x) x := fun x hx =>
    hasDeriv_sumRows (F := fun row x => row.gValue b (x * k)) (F' := fun row x => row.gRate b (x * k) / x) fun row hr => (Row.hasDeriv_gRateIn (h row hr) hk hx).1
  have d₂ : ∀ x, 0 < x → HasDerivAt (fun x => sumRows rows fun row => row.gRate b (x * k) / x) (sumRows rows fun row => -(row.gBendsInRate b (x * k) / x ^ 2)) x := fun x hx =>
    hasDeriv_sumRows (F := fun row x => row.gRate b (x * k) / x) (F' := fun row x => -(row.gBendsInRate b (x * k) / x ^ 2)) fun row hr => (Row.hasDeriv_gRateIn (h row hr) hk hx).2
  apply concaveOn_of_hasDerivWithinAt2_nonpos (convex_Ioi 0) (f' := fun x => sumRows rows fun row => row.gRate b (x * k) / x)
    (f'' := fun x => sumRows rows fun row => -(row.gBendsInRate b (x * k) / x ^ 2))
  · exact fun x hx => (d₁ x hx).continuousAt.continuousWithinAt
  · intro x hx; rw [interior_Ioi] at hx ⊢; exact (d₁ x hx).hasDerivWithinAt
  · intro x hx; rw [interior_Ioi] at hx ⊢; exact (d₂ x hx).hasDerivWithinAt
  · intro x hx
    rw [interior_Ioi] at hx
    have hx : 0 < x := hx
    exact sumRows_nonpos fun row hr => neg_nonpos.mpr (div_nonneg (Row.gBendsInRate_nonneg (h row hr) b (mul_pos hx hk)) (sq_nonneg x))

/-- **Lemma 4 (a)** for a Gompertz, that the sum can be put for `μ`: with a slope of at most `s` in size in the log of the rate at the line, and `s ≤ f μ`, no rate is higher by more than `s ^ 2 / (2 μ)`. -/
theorem gomp_better_rate_adds (h : ∀ row ∈ rows, row.Legal) (b : ℝ) (hk : 0 < k) {f s μ : ℝ} (most least : Row → ℝ)
    (hmost : ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → k * ageSize row.aliveAt q b ≤ most row)
    (hleast : ∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < least row ∧ least row ≤ k * ageSize row.l r b)
    (hμ : 0 < μ) (hμ' : μ ≤ sumRows rows fun row => if row.exact = 1 ∨ row.goneBy ≠ ⊤ then Row.leastBend row f (most row) (least row) else 0)
    (hs : |sumRows rows fun row => row.gRate b k| ≤ s) (hsf : s ≤ f * μ) {x : ℝ} (hx : 0 < x) :
    (sumRows rows fun row => row.gValue b (x * k)) ≤ (sumRows rows fun row => row.gValue b k) + s ^ 2 / (2 * μ) := by
  classical
  have d₁ : ∀ x, 0 < x → HasDerivAt (fun x => sumRows rows fun row => row.gValue b (x * k)) (sumRows rows fun row => row.gRate b (x * k) / x) x := fun x hx =>
    hasDeriv_sumRows (F := fun row x => row.gValue b (x * k)) (F' := fun row x => row.gRate b (x * k) / x) fun row hr => (Row.hasDeriv_gRateIn (h row hr) hk hx).1
  have d₂ : ∀ x, 0 < x → HasDerivAt (fun x => sumRows rows fun row => row.gRate b (x * k) / x) (sumRows rows fun row => -(row.gBendsInRate b (x * k) / x ^ 2)) x := fun x hx =>
    hasDeriv_sumRows (F := fun row x => row.gRate b (x * k) / x) (F' := fun row x => -(row.gBendsInRate b (x * k) / x ^ 2)) fun row hr => (Row.hasDeriv_gRateIn (h row hr) hk hx).2
  have := gain_any (g := fun x => sumRows rows fun row => row.gValue b (x * k)) hμ (gomp_conc h b hk) d₁ d₂ (f := f) (s := s) (fun x hx hxf => ?_) (by simpa using hs) hsf hx
  · simpa using this
  · rw [sumRows_neg, neg_le_neg_iff]
    refine hμ'.trans (sumRows_le fun row hr => ?_)
    split_ifs with hf
    · exact (gomp_row_bend_least (h row hr) hf b hk hx hxf (hmost row hr) (hleast row hr)).2
    · exact div_nonneg (Row.gBendsInRate_nonneg (h row hr) b (mul_pos hx hk)) (sq_nonneg x)

/-- **Lemma 4 (b)** of the first page for a Gompertz: with the slopes at some rates known, no rate adds more than a sum of steps. -/
theorem gomp_steps_gain (h : ∀ row ∈ rows, row.Legal) (b : ℝ) (hk : 0 < k) {x S : ℕ → ℝ} {m : ℕ} {S' : ℝ} (h0 : x 0 = 1) (hx : ∀ i < m, x i < x (i + 1))
    (hS : ∀ i ≤ m, (sumRows rows fun row => row.gRate b (x i * k)) ≤ S i) (hS' : -S' ≤ sumRows rows fun row => row.gRate b k) (hm : S m ≤ 0) {y : ℝ} (hy : 0 < y) :
    (sumRows rows fun row => row.gValue b (y * k)) ≤ (sumRows rows fun row => row.gValue b k) + max (∑ i ∈ Finset.range m, max (S i) 0 * (x (i + 1) / x i - 1)) (max S' 0) := by
  have xpos : ∀ i ≤ m, 0 < x i := fun i hi => by
    induction i with
    | zero => rw [h0]; exact one_pos
    | succ i ih => exact (ih (by omega)).trans (hx i (by omega))
  have share : ∀ (F : Row → ℝ) (c : ℝ), (sumRows rows fun row => F row / c) = sumRows rows F / c := fun F c => by
    unfold sumRows; simp only [div_eq_mul_inv]; rw [List.sum_map_mul_right]
  have := steps_gain (g := fun x => sumRows rows fun row => row.gValue b (x * k)) (g' := fun x => sumRows rows fun row => row.gRate b (x * k) / x) (gomp_conc h b hk)
    (fun x hx => hasDeriv_sumRows (F := fun row x => row.gValue b (x * k)) (F' := fun row x => row.gRate b (x * k) / x) fun row hr => (Row.hasDeriv_gRateIn (h row hr) hk hx).1)
    h0 hx (fun i hi => by rw [share, div_mul_cancel₀ _ (xpos i hi).ne']; exact hS i hi) (by simpa using hS') hm hy
  simpa using this

open Classical in
/-- **What a better rate adds at most** to the rates `K b`, at all shapes in `I`, by one of the ways of Lemma 4: `Adds` of `SolvedManyPeaksRate.lean` for a Gompertz. -/
def GAdds (rows : List Row) (I : Set ℝ) (K : ℝ → ℝ) (add : ℝ) : Prop :=
  (∃ (s f μ : ℝ) (most least : Row → ℝ), (∀ b ∈ I, |sumRows rows fun row => row.gRate b (K b)| ≤ s) ∧ (∀ b ∈ I, ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → K b * ageSize row.aliveAt q b ≤ most row) ∧
    (∀ b ∈ I, ∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < least row ∧ least row ≤ K b * ageSize row.l r b) ∧ 0 < μ ∧
    μ ≤ (sumRows rows fun row => if row.exact = 1 ∨ row.goneBy ≠ ⊤ then Row.leastBend row f (most row) (least row) else 0) ∧ s ≤ f * μ ∧ add = s ^ 2 / (2 * μ)) ∨
  ∃ (m : ℕ) (x S : ℕ → ℝ) (S' : ℝ), x 0 = 1 ∧ (∀ i < m, x i < x (i + 1)) ∧ (∀ b ∈ I, ∀ i ≤ m, (sumRows rows fun row => row.gRate b (x i * K b)) ≤ S i) ∧ (∀ b ∈ I, -S' ≤ sumRows rows fun row => row.gRate b (K b)) ∧ S m ≤ 0 ∧
    add = max (∑ i ∈ Finset.range m, max (S i) 0 * (x (i + 1) / x i - 1)) (max S' 0)

/-- **Lemma 4** for a Gompertz: no rate is higher than `K b` by more than that. -/
theorem gomp_adds_above (h : ∀ row ∈ rows, row.Legal) {I : Set ℝ} {K : ℝ → ℝ} {add : ℝ} {b : ℝ} (hA : GAdds rows I K add) (hI : b ∈ I) (hK : 0 < K b) (hk : 0 < k) :
    (sumRows rows fun row => row.gValue b k) ≤ (sumRows rows fun row => row.gValue b (K b)) + add := by
  classical
  have e : k = k / K b * K b := by rw [div_mul_cancel₀ _ hK.ne']
  rcases hA with ⟨s, f, μ, most, least, hs, hmost, hleast, hμ, hμ', hsf, rfl⟩ | ⟨m, x, S, S', h0, hx, hS, hS', hm, rfl⟩
  · rw [e]; exact gomp_better_rate_adds h b hK most least (hmost b hI) (hleast b hI) hμ (by convert hμ') (hs b hI) hsf (div_pos hk hK)
  · rw [e]; exact gomp_steps_gain h b hK h0 hx (hS b hI) (hS' b hI) hm (div_pos hk hK)

/-! ## Lemma 3 -/

/-- **Lemma 3 (a)** for a Gompertz: where no unit is known to have failed in a window without an end, the log-likelihood tends to `gTwo rows (b, 0)` as the rate goes to 0 at a held shape. -/
theorem gomp_limit_at_zero (h : ∀ row ∈ rows, row.Legal) (h0 : SolvedManyPeaksRows.openFound rows = 0) (b : ℝ) :
    Tendsto (fun k => gompLogLik rows b k) (𝓝[>] 0) (𝓝 (gTwo rows (b, 0))) := by
  have hc : ContinuousAt (fun k => gTwo rows (b, k)) 0 := (gTwo_deriv h (Or.inl h0)).1.continuousAt
  refine (hc.continuousWithinAt (s := Ioi 0)).tendsto.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with k hk using (gTwo_eq h b hk).symm

/-- **Lemma 3 (a)**: so it is not above the best limit `V`, or any number that no such limit is above. -/
theorem gomp_limit_not_above (h : ∀ row ∈ rows, row.Legal) (h0 : SolvedManyPeaksRows.openFound rows = 0) {V : ℝ}
    (hV : ∀ b c, Tendsto (fun k => gompLogLik rows b k) (𝓝[>] 0) (𝓝 c) → c ≤ V) (b : ℝ) : gTwo rows (b, 0) ≤ V := hV b _ (gomp_limit_at_zero h h0 b)

/-- The slope in the rate is that of the Weibull with the shape 1 on `flat b`. -/
lemma flat_inRate (h : ∀ row ∈ rows, row.Legal) (hz : (b, k) ∈ gDomain rows) : inRate (gTwo rows) (b, k) = inRate (inTwo (rows.map (flat b))) (1, k) := by
  refine (gTwo_deriv h hz).1.unique ?_
  have := (inTwo_deriv (flat_rows_legal h b) (show (1, k) ∈ domain (rows.map (flat b)) from ⟨one_pos, hz.imp (fun c => (flat_rows_open h b).trans c) id⟩)).1.add_const
    (sumRows rows fun row => row.n * (row.exact * (b * row.aliveAt)))
  exact this.congr_of_eventuallyEq (Eventually.of_forall fun x => gTwo_flat h b x)

/-- At one shape the curve is that of the Weibull with the shape 1 on `flat b`, but for a number. -/
lemma gHighest_flat (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (b : ℝ) {V : ℝ} (hV : highest (rows.map (flat b)) 1 ≤ V) :
    gHighest rows b ≤ V + sumRows rows fun row => row.n * (row.exact * (b * row.aliveAt)) := by
  have hL := flat_rows_legal h b
  have same : ∀ k, 0 < k → gompLogLik rows b k = logLik (rows.map (flat b)) (scaleAt 1 (k / 1)) 1 + sumRows rows fun row => row.n * (row.exact * (b * row.aliveAt)) := fun k hk => by
    rw [gTwo_eq h b hk, gTwo_flat h b k, ← inTwo_eq hL one_pos hk]
  have hb : BddAbove ((fun alpha => logLik (rows.map (flat b)) alpha 1) '' Ioi 0) := by
    refine ⟨gHighest rows b - sumRows rows fun row => row.n * (row.exact * (b * row.aliveAt)), ?_⟩
    rintro _ ⟨alpha, ha, rfl⟩
    have ha : 0 < alpha := ha
    have hr : 0 < alpha ^ (-(1:ℝ)) := rpow_pos_of_pos ha _
    have e := same _ hr
    rw [div_one, scaleAt_rate ha one_pos] at e
    have := gLik_le_highest h hD (b := b) hr
    simp only; linarith
  refine SolvedGompertzDown.gHighest_le fun k hk => ?_
  rw [same k hk]
  have := le_csSup hb ⟨scaleAt 1 (k / 1), scaleAt_pos (by simpa using hk), rfl⟩
  unfold highest at hV
  simp only at this
  linarith

/-- **Lemma 3 (b)** of the first page for a Gompertz: let the slope in the rate at 0 be at most `g`. If `g ≤ 0`, no value at this shape is above that at the rate 0. If `0 < g ≤ K μ`, with `μ` the page's
(`zeroBend`), none is above it by more than `g ^ 2 / (2 μ)`. -/
theorem gomp_rate_zero_ceiling (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (h0 : SolvedManyPeaksRows.openFound rows = 0) (b : ℝ) {g : ℝ} (hg : inRate (gTwo rows) (b, 0) ≤ g) :
    (g ≤ 0 → gHighest rows b ≤ gTwo rows (b, 0)) ∧
    ∀ {K : ℝ} {E₁ E₂ : Row → ℝ}, 0 < K → (∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → ageSize row.aliveAt q b ≤ E₁ row) →
      (∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < E₂ row ∧ E₂ row ≤ ageSize row.l r b) → 0 < g → g ≤ K * zeroBend rows K E₁ E₂ →
      gHighest rows b ≤ gTwo rows (b, 0) + g ^ 2 / (2 * zeroBend rows K E₁ E₂) := by
  have hL := flat_rows_legal h b
  have h0' : SolvedManyPeaksRows.openFound (rows.map (flat b)) = 0 := (flat_rows_open h b).trans h0
  have slope : (sumRows (rows.map (flat b)) fun row => Row.smoothSlope row 1 0) = inRate (gTwo rows) (b, 0) := by
    rw [flat_inRate h (Or.inl h0)]
    have first : HasDerivAt (fun k => inTwo (rows.map (flat b)) (1, k)) (sumRows (rows.map (flat b)) fun row => Row.smoothSlope row 1 0) 0 := by
      have : (fun k => inTwo (rows.map (flat b)) (1, k)) = fun k => sumRows (rows.map (flat b)) fun row => Row.smoothPart row (1, k) := by
        funext k; simp [inTwo, h0', smoothPart]
      rw [this]
      exact sum_hasDeriv (F := fun row k => Row.smoothPart row (1, k)) _ fun row => hasDeriv_smooth row 1 0
    exact first.unique (inTwo_deriv hL ⟨one_pos, Or.inl h0'⟩).1
  obtain ⟨z₁, z₂⟩ := rate_zero_ceiling hL h0' one_pos (slope.le.trans hg)
  constructor
  · intro hg0
    refine (gHighest_flat h hD b (z₁ hg0)).trans (le_of_eq ?_)
    rw [gTwo_flat h b 0]
  · intro K E₁ E₂ hK h₁ h₂ hg0 hgK
    let A₁ : Row → ℝ := fun row => onEnd (fun q => hazSize row.aliveAt q 1) row.goneBy
    let A₂ : Row → ℝ := fun row => onEnd (fun r => hazSize row.l r 1) row.r
    have μ0 : 0 < zeroBend rows K E₁ E₂ := (mul_pos_iff_of_pos_left hK).mp (hg0.trans_le hgK)
    -- with the hazards themselves the number is no less
    have more : zeroBend rows K E₁ E₂ ≤ zeroBend (rows.map (flat b)) K A₁ A₂ := by
      unfold zeroBend
      rw [sums_two, sums_two]
      unfold sumRows
      rw [List.map_map]
      refine List.sum_le_sum fun row hr => ?_
      obtain ⟨hn, -, hla, hag, hlr, -⟩ := row.parts (h row hr)
      obtain ⟨e₁, -, e₃, e₄, e₅, e₆⟩ := flat_parts (h row hr) b
      simp only [Function.comp, A₁, A₂, e₁, e₃, e₄, e₅, e₆, onEnd_map, hazSize_one, sub_zero]
      refine sub_le_sub (mul_le_mul_of_nonneg_left (onEnd_mono fun r hr' => ?_) (by positivity)) (mul_le_mul_of_nonneg_left (onEnd_mono fun q hq => ?_) (by norm_num))
      · obtain ⟨i₁, i₂⟩ := h₂ row hr r hr'
        rw [hr', gEnd_coe]
        exact mul_le_mul_of_nonneg_left (chiOf_mono (mul_pos hK i₁) (mul_le_mul_of_nonneg_left i₂ hK.le)) hn.le
      · have hlt := WithTop.coe_lt_coe.mp (hq ▸ hag)
        rw [hq, gEnd_coe, ageSize_add hla hlt.le, add_sub_cancel_left]
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (ageSize_pos hlt b).le (h₁ row hr q hq) 2) hn.le
    have := z₂ (K := K) (E₁ := A₁) (E₂ := A₂) hK (fun row _ q hq => by simp only [A₁]; rw [hq, gEnd_coe]) (fun row hr r hr' => ?_) hg0 (hgK.trans (mul_le_mul_of_nonneg_left more hK.le))
    · refine (gHighest_flat h hD b this).trans ?_
      rw [gTwo_flat h b 0]
      have : g ^ 2 / (2 * zeroBend (rows.map (flat b)) K A₁ A₂) ≤ g ^ 2 / (2 * zeroBend rows K E₁ E₂) := by gcongr
      linarith
    · obtain ⟨-, hl, -, -, hlr, -⟩ := row.parts (hL row hr)
      simp only [A₂]
      rw [hr', gEnd_coe]
      exact ⟨hazSize_pos hl (WithTop.coe_lt_coe.mp (hr' ▸ hlr)) one_pos, le_rfl⟩

/-- **The slope at a rate of 0** for a Gompertz, after Lemma 3 of the first page. -/
theorem gomp_slope_at_zero (h : ∀ row ∈ rows, row.Legal) (h0 : SolvedManyPeaksRows.openFound rows = 0) (b : ℝ) :
    inRate (gTwo rows) (b, 0) = sumRows rows fun row => if row.r = ⊤ then -(row.n * ageSize row.l row.aliveAt b) else
      1 / 2 * (row.n * (onEnd (fun r => onEnd (fun q => ageSize q r b) row.stop) row.r - ageSize row.l row.aliveAt b)) := by
  have hL := flat_rows_legal h b
  have h0' : SolvedManyPeaksRows.openFound (rows.map (flat b)) = 0 := (flat_rows_open h b).trans h0
  have first : HasDerivAt (fun k => inTwo (rows.map (flat b)) (1, k)) (sumRows (rows.map (flat b)) fun row => Row.smoothSlope row 1 0) 0 := by
    have : (fun k => inTwo (rows.map (flat b)) (1, k)) = fun k => sumRows (rows.map (flat b)) fun row => Row.smoothPart row (1, k) := by
      funext k; simp [inTwo, h0', smoothPart]
    rw [this]
    exact sum_hasDeriv (F := fun row k => Row.smoothPart row (1, k)) _ fun row => hasDeriv_smooth row 1 0
  rw [flat_inRate h (Or.inl h0), ← first.unique (inTwo_deriv hL ⟨one_pos, Or.inl h0'⟩).1, slope_at_zero hL h0']
  unfold sumRows
  rw [List.map_map]
  refine congrArg List.sum (List.map_congr_left fun row hr => ?_)
  obtain ⟨-, hl, hla, hag, hlr, -⟩ := row.parts (h row hr)
  obtain ⟨e₁, -, e₃, e₄, e₅, -⟩ := flat_parts (h row hr) b
  have e₇ : (flat b row).stop = row.stop.map fun q => ageSize row.l q b := by
    obtain ⟨seen, l, r, n⟩ := row
    cases seen <;> rfl
  have ho : ∀ q r : ℝ, row.stop = q → row.r = r → row.l ≤ q ∧ q ≤ r := fun q r hq hr' => by
    obtain ⟨seen, l, r', n⟩ := row
    obtain ⟨-, -, hh⟩ := h _ hr
    cases seen with
    | failedAt x => obtain rfl : x = q := WithTop.coe_injective hq; exact ⟨hh.1.le, WithTop.coe_le_coe.mp (hr' ▸ hh.2)⟩
    | running x =>
      obtain rfl : q = r := WithTop.coe_injective (hq.symm.trans hr')
      exact ⟨(WithTop.coe_lt_coe.mp (hr' ▸ hlr)).le, le_rfl⟩
    | failedBy x => obtain rfl : x = q := WithTop.coe_injective hq; exact ⟨hh.1.le, WithTop.coe_le_coe.mp (hr' ▸ hh.2)⟩
    | failedBetween a x => obtain rfl : x = q := WithTop.coe_injective hq; exact ⟨hh.1.trans hh.2.1.le, WithTop.coe_le_coe.mp (hr' ▸ hh.2.2)⟩
  simp only [Function.comp, flat_top, e₁, e₃, e₄, hazSize_one, sub_zero]
  split_ifs with c
  · rfl
  · congr 3
    rw [e₅, e₇, onEnd_map]
    refine onEnd_same fun r hr' => ?_
    rw [onEnd_map]
    refine onEnd_same fun q hq => ?_
    obtain ⟨i₁, i₂⟩ := ho q r hq hr'
    rw [ageSize_add i₁ i₂, add_sub_cancel_left]

end Surpyval.SolvedGompertzRate

#print axioms Surpyval.SolvedGompertzRate.gomp_row_bend_least
#print axioms Surpyval.SolvedGompertzRate.gomp_better_rate_adds
#print axioms Surpyval.SolvedGompertzRate.gomp_steps_gain
#print axioms Surpyval.SolvedGompertzRate.gomp_limit_at_zero
#print axioms Surpyval.SolvedGompertzRate.gomp_rate_zero_ceiling
#print axioms Surpyval.SolvedGompertzRate.gomp_slope_at_zero
