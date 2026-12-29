import SurpyvalProofs.SolvedGompertzNumbers
import SurpyvalProofs.SolvedManyPeaksZero

/-!
# Lemma 1 (d) of the page on the solved Gompertz

`docs/proofs/solved_gompertz.rst`, Lemma 1 (d): Lemmas 3 and 4 of `docs/proofs/solved_many_peaks.rst` hold for a Gompertz at every shape. Each is said of one shape, and there a Gompertz is a Weibull with the shape 1 on the stretched ages (`gomp_lik`), so they are those of that page with `spanOf`, the integral of `exp (b y)`, for the hazard at a rate of 1.

* `gomp_limit_at_zero`, `gomp_limit_not_above`: Lemma 3 (a). `gomp_rate_zero`: Lemma 3 (b).
* `gomp_better_rate`: Lemma 4 (a). `gomp_rate_steps`: Lemma 4 (b).
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzRate

open SolvedGompertzRows SolvedGompertzCeiling SolvedGompertzNumbers SolvedManyPeaksCeiling SolvedManyPeaksBest SolvedManyPeaksBend SolvedManyPeaksRows SolvedManyPeaksZero SolvedManyPeaksRate

variable {rows : List Row} {b k : ℝ}

/-- Two rows with one image are one. -/
lemma stretched_one (b : ℝ) : Function.Injective (stretched b) := by
  have g := (grown_mono b).injective
  have a : ∀ q r : WithTop ℝ, ageOf b q = ageOf b r → q = r := fun q r h => by
    induction q with
    | top => induction r with
      | top => rfl
      | coe r => simp [ageOf] at h
    | coe q => induction r with
      | top => simp [ageOf] at h
      | coe r => simp only [ageOf, WithTop.coe_inj] at h; rw [g h]
  rintro ⟨s, l, r, n⟩ ⟨s', l', r', n'⟩ h
  cases s <;> cases s' <;> simp only [stretched, Row.mk.injEq, Seen.failedAt.injEq, Seen.running.injEq, Seen.failedBy.injEq, Seen.failedBetween.injEq, reduceCtorEq, false_and] at h ⊢
  · exact ⟨g h.1, g h.2.1, a _ _ h.2.2.1, h.2.2.2⟩
  · exact ⟨g h.1, g h.2.1, a _ _ h.2.2.1, h.2.2.2⟩
  · exact ⟨g h.1, g h.2.1, a _ _ h.2.2.1, h.2.2.2⟩
  · exact ⟨⟨g h.1.1, g h.1.2⟩, g h.2.1, a _ _ h.2.2.1, h.2.2.2⟩

/-- Numbers that go with the rows, for the stretched ones. -/
noncomputable def carried (b : ℝ) (E : Row → ℝ) : Row → ℝ := Function.extend (stretched b) E 0

lemma carried_at (b : ℝ) (E : Row → ℝ) (row : Row) : carried b E (stretched b row) = E row := (stretched_one b).extend_apply E 0 row

lemma ageOf_eq {q : WithTop ℝ} {x : ℝ} (h : ageOf b q = x) : ∃ y : ℝ, q = y ∧ x = grown b y := by
  induction q with
  | top => simp [ageOf] at h
  | coe q => exact ⟨q, rfl, (WithTop.coe_inj.mp h).symm⟩

lemma ageOf_top (b : ℝ) (q : WithTop ℝ) : ageOf b q = ⊤ ↔ q = ⊤ := by
  induction q with
  | top => simp [ageOf]
  | coe r => simp [ageOf]

lemma sum_same (F G : Row → ℝ) (b : ℝ) (h : ∀ row, F (stretched b row) = G row) : sumRows (rows.map (stretched b)) F = sumRows rows G := by
  unfold sumRows; rw [List.map_map]; exact congrArg _ (List.map_congr_left fun row _ => h row)

/-- The likelihood, from the values of the stretched rows. -/
lemma lik_values (h : ∀ row ∈ rows, row.Legal) (b : ℝ) (hk : 0 < k) : gLik rows b k = (sumRows (rows.map (stretched b)) fun row => row.valueAt 1 k) + b * sumAges rows := by
  rw [← gTwo_eq h b hk, gTwo_same, ← inTwo_eq (all_legal h b) one_pos hk, ← logLik_sumRows (all_legal h b) one_pos hk]; rfl

/-! ## Lemma 3 -/

/-- **Lemma 3 (a)** at every shape of a Gompertz, the limit: with no unit known to have failed in a window without an end the log-likelihood tends to `gTwo rows (b, 0)` as the rate goes to 0. -/
theorem gomp_limit_at_zero (h : ∀ row ∈ rows, row.Legal) (h0 : openFound rows = 0) (b : ℝ) : Tendsto (gLik rows b) (𝓝[>] 0) (𝓝 (gTwo rows (b, 0))) := by
  have hc : ContinuousAt (fun k => gTwo rows (b, k)) 0 := (gTwo_deriv h (Or.inl h0)).1.continuousAt
  refine (hc.continuousWithinAt (s := Ioi 0)).congr' ?_
  filter_upwards [self_mem_nhdsWithin] with k hk
  exact gTwo_eq h b hk

/-- **Lemma 3 (a)**: that is not above the best limit `V`, a number that no limit of the log-likelihood is above. -/
theorem gomp_limit_not_above (h : ∀ row ∈ rows, row.Legal) (h0 : openFound rows = 0) {V : ℝ} (hV : ∀ b c, Tendsto (gLik rows b) (𝓝[>] 0) (𝓝 c) → c ≤ V) (b : ℝ) : gTwo rows (b, 0) ≤ V :=
  hV b _ (gomp_limit_at_zero h h0 b)

lemma zeroBend_same (b K : ℝ) (E₁ E₂ : Row → ℝ) : zeroBend (rows.map (stretched b)) K (carried b E₁) (carried b E₂) = zeroBend rows K E₁ E₂ := by
  have e₁ : (sumRows (rows.map (stretched b)) fun row => onEnd (fun _ => row.n * chiOf (K * carried b E₂ row)) row.r) = sumRows rows fun row => onEnd (fun _ => row.n * chiOf (K * E₂ row)) row.r :=
    sum_same _ _ b fun row => by
      obtain ⟨-, -, -, -, e5, e6⟩ := stretched_parts b row
      rw [e5, e6, onEnd_age, carried_at]
  have e₂ : (sumRows (rows.map (stretched b)) fun row => onEnd (fun _ => row.n * carried b E₁ row ^ 2) row.goneBy) = sumRows rows fun row => onEnd (fun _ => row.n * E₁ row ^ 2) row.goneBy :=
    sum_same _ _ b fun row => by
      obtain ⟨-, -, e3, -, -, e6⟩ := stretched_parts b row
      rw [e3, e6, onEnd_age, carried_at]
  unfold zeroBend; rw [e₁, e₂]

/-- **Lemma 3 (b)** at every shape of a Gompertz: let the slope in the rate at 0 be at most `g`. If `g ≤ 0`, no value at this shape is above that at the rate 0. If `0 < g ≤ K μ`, with `μ` the page's (`zeroBend`), none is above it by more than `g ^ 2 / (2 μ)`. -/
theorem gomp_rate_zero (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (h0 : openFound rows = 0) (b : ℝ) {g : ℝ} (hg : inRate (gTwo rows) (b, 0) ≤ g) :
    (g ≤ 0 → gHighest rows b ≤ gTwo rows (b, 0)) ∧
    ∀ {K : ℝ} {E₁ E₂ : Row → ℝ}, 0 < K → (∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → spanOf row.aliveAt q b ≤ E₁ row) →
      (∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < E₂ row ∧ E₂ row ≤ spanOf row.l r b) → 0 < g → g ≤ K * zeroBend rows K E₁ E₂ →
      gHighest rows b ≤ gTwo rows (b, 0) + g ^ 2 / (2 * zeroBend rows K E₁ E₂) := by
  have hs := all_legal h b
  have h0' : openFound (rows.map (stretched b)) = 0 := by rw [openFounds_same]; exact h0
  have slope : (sumRows (rows.map (stretched b)) fun row => Row.smoothSlope row 1 0) = inRate (gTwo rows) (b, 0) := by
    have first : HasDerivAt (fun k => gTwo rows (b, k)) (sumRows (rows.map (stretched b)) fun row => Row.smoothSlope row 1 0) 0 := by
      have : (fun k => gTwo rows (b, k)) = fun k => (sumRows (rows.map (stretched b)) fun row => Row.smoothPart row (1, k)) + b * sumAges rows := by
        funext k; rw [gTwo_same, inTwo, h0', zero_mul, zero_add]; rfl
      rw [this]
      exact (sum_hasDeriv (F := fun row k => Row.smoothPart row (1, k)) _ fun row => hasDeriv_smooth row 1 0).add_const _
    exact first.unique (gTwo_deriv h (Or.inl h0)).1
  obtain ⟨p₁, p₂⟩ := rate_zero_ceiling hs h0' one_pos (slope.le.trans hg)
  have hh : gHighest rows b = highest (rows.map (stretched b)) 1 + b * sumAges rows := by
    obtain ⟨lo, hi, -, -, q⟩ := rate_between hs (apart_same hD b) one_pos (B := 1)
    obtain ⟨t, -, -, -, e⟩ := q 1 ⟨le_rfl, le_rfl⟩
    have l := (gHighest_lub h hD b)
    -- the values are those of the stretched rows
    have l' : IsLUB ((fun alpha => logLik (rows.map (stretched b)) alpha 1) '' Ioi 0) (gHighest rows b - b * sumAges rows) := by
      refine ⟨?_, fun M hM => ?_⟩
      · rintro _ ⟨a, ha, rfl⟩
        have ha : 0 < a := ha
        have := l.1 ⟨1 / a, mem_Ioi.mpr (by positivity), rfl⟩
        rw [gomp_lik h b (by positivity), one_div_one_div] at this
        change logLik _ a 1 ≤ _; linarith
      · have : gHighest rows b ≤ M + b * sumAges rows := l.2 (by
          rintro _ ⟨k, hk, rfl⟩
          have hk : 0 < k := hk
          rw [gomp_lik h b hk]
          have := hM ⟨1 / k, mem_Ioi.mpr (by positivity), rfl⟩
          exact add_le_add this le_rfl)
        linarith
    exact (gomp_highest h b l').2
  refine ⟨fun hg0 => ?_, fun {K E₁ E₂} hK h₁ h₂ hg0 hgK => ?_⟩
  · rw [hh, gTwo_same]; exact add_le_add (p₁ hg0) le_rfl
  · have := p₂ (K := K) (E₁ := carried b E₁) (E₂ := carried b E₂) hK (fun row hr q hq => ?_) (fun row hr r hr' => ?_) hg0 (by rw [zeroBend_same]; exact hgK)
    · rw [zeroBend_same] at this
      rw [hh, gTwo_same]; linarith
    · obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hr
      obtain ⟨-, e2, e3, -, -, -⟩ := stretched_parts b row
      rw [e3] at hq
      obtain ⟨y, hy, rfl⟩ := ageOf_eq hq
      rw [carried_at, e2, span_haz]; exact h₁ row hrow y hy
    · obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hr
      obtain ⟨-, -, -, e4, e5, -⟩ := stretched_parts b row
      rw [e5] at hr'
      obtain ⟨y, hy, rfl⟩ := ageOf_eq hr'
      rw [carried_at, e4, span_haz]; exact h₂ row hrow y hy

/-! ## Lemma 4 -/

/-- The slope in `log k` at a held shape, from the stretched rows. -/
noncomputable def gRateSum (rows : List Row) (b k : ℝ) : ℝ := sumRows (rows.map (stretched b)) fun row => row.inRate 1 k

lemma gRateSum_is (h : ∀ row ∈ rows, row.Legal) (b : ℝ) (hk : 0 < k) : gRateSum rows b k = inRate (gTwo rows) (b, k) * k := by
  rw [gRateSum, ← inRate_rows (all_legal h b) one_pos hk, ← (rate_same h (Or.inr hk)).1]

/-- **Lemma 4 (a)** at every shape of a Gompertz: each row known to have failed adds at least `Row.leastBend`, a number that is not below 0, to minus the second slope in the rate; with `μ` at most their sum, a slope of at most `s` in size in the log of the rate at the rate `k`, and `s ≤ f μ`, no rate is higher by more than `s ^ 2 / (2 μ)`. -/
theorem gomp_better_rate (h : ∀ row ∈ rows, row.Legal) (b : ℝ) (hk : 0 < k) {f s μ : ℝ} (most least : Row → ℝ)
    (hmost : ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → k * spanOf row.aliveAt q b ≤ most row)
    (hleast : ∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < least row ∧ least row ≤ k * spanOf row.l r b)
    (hμ : 0 < μ) (hμ' : μ ≤ sumRows rows fun row => if row.exact = 1 ∨ row.goneBy ≠ ⊤ then Row.leastBend row f (most row) (least row) else 0)
    (hs : |inRate (gTwo rows) (b, k) * k| ≤ s) (hsf : s ≤ f * μ) {k' : ℝ} (hk' : 0 < k') : gLik rows b k' ≤ gLik rows b k + s ^ 2 / (2 * μ) := by
  classical
  have e : (sumRows (rows.map (stretched b)) fun row => if row.exact = 1 ∨ row.goneBy ≠ ⊤ then Row.leastBend row f (carried b most row) (carried b least row) else 0) =
      sumRows rows fun row => if row.exact = 1 ∨ row.goneBy ≠ ⊤ then Row.leastBend row f (most row) (least row) else 0 := by
    refine sum_same _ _ b fun row => ?_
    obtain ⟨e1, -, e3, -, e5, e6⟩ := stretched_parts b row
    simp only [Row.leastBend, e1, e3, e5, e6, carried_at, ageOf_top, ne_eq]
  have := better_rate_adds (all_legal h b) one_pos hk (f := f) (s := s) (μ := μ) (carried b most) (carried b least) (fun row hr q hq => ?_) (fun row hr r hr' => ?_) hμ (hμ'.trans e.ge)
    (by rw [← gRateSum, gRateSum_is h b hk]; exact hs) hsf (div_pos hk' hk)
  · rw [div_mul_cancel₀ _ hk.ne'] at this
    rw [lik_values h b hk, lik_values h b hk']; linarith
  · obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hr
    obtain ⟨-, e2, e3, -, -, -⟩ := stretched_parts b row
    rw [e3] at hq
    obtain ⟨y, hy, rfl⟩ := ageOf_eq hq
    rw [carried_at, e2, span_haz]; exact hmost row hrow y hy
  · obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hr
    obtain ⟨-, -, -, e4, e5, -⟩ := stretched_parts b row
    rw [e5] at hr'
    obtain ⟨y, hy, rfl⟩ := ageOf_eq hr'
    rw [carried_at, e4, span_haz]; exact hleast row hrow y hy

/-- **Lemma 4 (b)** at every shape of a Gompertz: with `S i` at least the slope in the log of the rate at the rates `x i * k`, `1 = x 0 < x 1 < ...`, the last below 0, and `- S'` at most that at `k`, no rate is higher than `k` by more than the sum of the steps. -/
theorem gomp_rate_steps (h : ∀ row ∈ rows, row.Legal) (b : ℝ) (hk : 0 < k) {x S : ℕ → ℝ} {m : ℕ} {S' : ℝ} (h0 : x 0 = 1) (hx : ∀ i < m, x i < x (i + 1))
    (hS : ∀ i ≤ m, inRate (gTwo rows) (b, x i * k) * (x i * k) ≤ S i) (hS' : -S' ≤ inRate (gTwo rows) (b, k) * k) (hm : S m < 0) {k' : ℝ} (hk' : 0 < k') :
    gLik rows b k' ≤ gLik rows b k + max (∑ i ∈ Finset.range m, max (S i) 0 * (x (i + 1) / x i - 1)) (max S' 0) := by
  have pos : ∀ i ≤ m, 0 < x i := by
    intro i
    induction i with
    | zero => exact fun _ => h0 ▸ one_pos
    | succ i ih => exact fun hi => (ih (Nat.le_of_succ_le hi)).trans (hx i hi)
  have := rows_steps_gain (all_legal h b) one_pos hk h0 hx (S := S) (S' := S') (fun i hi => by rw [← gRateSum, gRateSum_is h b (mul_pos (pos i hi) hk)]; exact hS i hi)
    (by rw [← gRateSum, gRateSum_is h b hk]; exact hS') hm (div_pos hk' hk)
  rw [div_mul_cancel₀ _ hk.ne'] at this
  rw [lik_values h b hk, lik_values h b hk']; linarith

end Surpyval.SolvedGompertzRate

#print axioms Surpyval.SolvedGompertzRate.gomp_limit_at_zero
#print axioms Surpyval.SolvedGompertzRate.gomp_limit_not_above
#print axioms Surpyval.SolvedGompertzRate.gomp_rate_zero
#print axioms Surpyval.SolvedGompertzRate.gomp_better_rate
#print axioms Surpyval.SolvedGompertzRate.gomp_rate_steps
