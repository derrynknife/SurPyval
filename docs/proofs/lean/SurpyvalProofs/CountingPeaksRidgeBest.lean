import SurpyvalProofs.SolvedManyPeaksTops
import SurpyvalProofs.SolvedManyPeaksRanges
import SurpyvalProofs.SolvedGompertzRanges

/-!
# At a best rate the likelihood bends down

For Theorem 10 of `docs/proofs/counting_peaks.rst`. Let the rows be of any kind in any window, let some row say something, and let the slope in the rate be 0 at a rate above 0. Then some row ends before its window does: if none did, no row would gain from a higher rate, and the one that says something
would lose. So the second slope is below 0 there (`best_bends`, and `g_best_bends` for a Gompertz), and the highest value over the rates is at such a rate.
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksRidgeBest

open SolvedManyPeaksBest SolvedManyPeaksCeiling SolvedManyPeaksTops SolvedManyPeaksRanges SolvedManyPeaksRate SolvedGompertzPieces SolvedGompertzRate SolvedGompertzStrips SolvedGompertzCurve

variable {rows : List Row}

lemma eta_above {z : ℝ} (hz : 0 < z) : 1 < z + etaOf z := by
  unfold etaOf
  have := expm1_pos hz
  have h1 : z + z / (exp z - 1) = z * exp z / (exp z - 1) := by field_simp; ring
  rw [h1, lt_div_iff₀ this]
  have h2 := add_one_lt_exp (neg_ne_zero.mpr hz.ne')
  have h3 : exp (-z) * exp z = 1 := by rw [← exp_add]; simp
  nlinarith [exp_pos z]

/-- `z + η(z)` rises. -/
lemma eta_plus {x y : ℝ} (hx : 0 < x) (hxy : x < y) : etaOf x < etaOf y + (y - x) := by
  have key : StrictMonoOn (fun z => z + etaOf z) (Ioi 0) := by
    refine strictMonoOn_of_deriv_pos (convex_Ioi 0) (fun z hz => (continuousAt_id.add (hasDeriv_etaOf hz).continuousAt).continuousWithinAt) fun z hz => ?_
    rw [interior_Ioi] at hz
    have hz : 0 < z := hz
    rw [show deriv (fun z => z + etaOf z) z = _ from ((hasDerivAt_id z).add (hasDeriv_etaOf hz)).deriv]
    have e := etaOf_lt_one hz
    have p := etaOf_pos hz
    have m := eta_above hz
    rw [show 1 + etaOf z * (1 - z - etaOf z) / z = (z + etaOf z * (1 - z - etaOf z)) / z by field_simp]
    refine div_pos ?_ hz
    nlinarith
  have := key (mem_Ioi.mpr hx) (mem_Ioi.mpr (hx.trans hxy)) hxy
  simp only at this; linarith

/-- A row that does not end before its window does never gains from a higher rate, and it loses if it says something. `σ p q` is the hazard from `p` to `q`, over the rate. -/
lemma late_row {row : Row} (h : row.Legal) (hE : ¬∃ e, Row.EarlyAt e row) {k : ℝ} (hk : 0 < k) {σ : ℝ → ℝ → ℝ} (self : ∀ p, σ p p = 0) (pos : ∀ p q, 0 ≤ p → p < q → 0 < σ p q)
    (add : ∀ p q r, 0 ≤ p → p ≤ q → q ≤ r → σ p r = σ p q + σ q r) :
    row.n * (row.exact - k * σ row.l row.aliveAt + onEnd (fun q => etaOf (k * σ row.aliveAt q)) row.goneBy - onEnd (fun r => etaOf (k * σ row.l r)) row.r) ≤ 0 ∧
    (row.Says → row.n * (row.exact - k * σ row.l row.aliveAt + onEnd (fun q => etaOf (k * σ row.aliveAt q)) row.goneBy - onEnd (fun r => etaOf (k * σ row.l r)) row.r) < 0) := by
  -- a range up to the end of its window
  have range : ∀ {l a r : ℝ}, 0 ≤ l → l ≤ a → a < r → 0 - k * σ l a + etaOf (k * σ a r) - etaOf (k * σ l r) ≤ 0 ∧ (l < a → 0 - k * σ l a + etaOf (k * σ a r) - etaOf (k * σ l r) < 0) := fun {l a r} hl hla har => by
    have s : l < a → 0 - k * σ l a + etaOf (k * σ a r) - etaOf (k * σ l r) < 0 := fun lt => by
      have p1 := mul_pos hk (pos l a hl lt)
      have p2 := mul_pos hk (pos a r (hl.trans hla) har)
      have e : k * σ l r = k * σ l a + k * σ a r := by rw [add l a r hl hla har.le]; ring
      have := eta_plus p2 (show k * σ a r < k * σ l r by linarith)
      linarith
    refine ⟨?_, s⟩
    rcases hla.eq_or_lt with rfl | lt
    · rw [self]; simp
    · exact (s lt).le
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, hs⟩ := h
  simp only at hn hl
  suffices t : (Row.exact ⟨seen, l, r, n⟩ - k * σ l (Row.aliveAt ⟨seen, l, r, n⟩) + onEnd (fun q => etaOf (k * σ (Row.aliveAt ⟨seen, l, r, n⟩) q)) (Row.goneBy ⟨seen, l, r, n⟩) - onEnd (fun r => etaOf (k * σ l r)) r) ≤ 0 ∧
      (Row.Says ⟨seen, l, r, n⟩ → (Row.exact ⟨seen, l, r, n⟩ - k * σ l (Row.aliveAt ⟨seen, l, r, n⟩) + onEnd (fun q => etaOf (k * σ (Row.aliveAt ⟨seen, l, r, n⟩) q)) (Row.goneBy ⟨seen, l, r, n⟩) - onEnd (fun r => etaOf (k * σ l r)) r) < 0) from
    ⟨mul_nonpos_of_nonneg_of_nonpos hn.le t.1, fun s => mul_neg_of_pos_of_neg hn (t.2 s)⟩
  cases seen with
  | failedAt x =>
    simp only at hs
    have hr : r = (x : WithTop ℝ) := by
      by_contra c
      exact hE ⟨x, rfl, lt_of_le_of_ne hs.2 (Ne.symm c)⟩
    subst hr
    have := eta_above (mul_pos hk (pos l x hl hs.1))
    have t : (1:ℝ) - k * σ l x + 0 - etaOf (k * σ l x) < 0 := by linarith
    exact ⟨t.le, fun _ => t⟩
  | running x =>
    simp only at hs
    induction r with
    | top =>
      have s : l < x → (0:ℝ) - k * σ l x + 0 - 0 < 0 := fun lt => by linarith [mul_pos hk (pos l x hl lt)]
      refine ⟨?_, s⟩
      rcases hs.1.eq_or_lt with rfl | lt
      · change (0:ℝ) - k * σ l l + 0 - 0 ≤ 0
        rw [self]; simp
      · exact (s lt).le
    | coe r => exact range hl hs.1 (WithTop.coe_lt_coe.mp hs.2)
  | failedBy x =>
    simp only at hs
    have hr : r = (x : WithTop ℝ) := by
      by_contra c
      exact hE ⟨x, rfl, lt_of_le_of_ne hs.2 (Ne.symm c)⟩
    subst hr
    exact ⟨(range hl le_rfl hs.1).1, fun s => absurd s (lt_irrefl _)⟩
  | failedBetween a c =>
    simp only at hs
    have hr : r = (c : WithTop ℝ) := by
      by_contra h
      exact hE ⟨c, rfl, lt_of_le_of_ne hs.2.2 (Ne.symm h)⟩
    subst hr
    exact ⟨(range hl hs.1 hs.2.1).1, fun s => (range hl hs.1 hs.2.1).2 (s.resolve_right (lt_irrefl _))⟩

/-- Some row ends before its window does, if the slopes add up to 0. -/
lemma some_early {F : Row → ℝ} (hs : ∃ row ∈ rows, row.Says) (late : ∀ row ∈ rows, (¬∃ e, Row.EarlyAt e row) → F row ≤ 0 ∧ (row.Says → F row < 0)) (h0 : sumRows rows F = 0) : ∃ row ∈ rows, ∃ e, Row.EarlyAt e row := by
  by_contra c
  push Not at c
  have l : ∀ row ∈ rows, F row ≤ 0 ∧ (row.Says → F row < 0) := fun row hr => late row hr (fun ⟨e, he⟩ => c row hr e he)
  obtain ⟨row, hr, s⟩ := hs
  have := sumRows_pos (rows := rows) (F := fun row => -F row) (fun row hr => neg_nonneg.mpr (l row hr).1) ⟨row, hr, neg_pos.mpr ((l row hr).2 s)⟩
  rw [sumRows_neg, h0] at this
  simp at this

lemma early_at_best (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) (h0 : rateSum rows b k = 0) : ∃ row ∈ rows, ∃ e, Row.EarlyAt e row :=
  some_early hs (F := fun row => row.inRate b k) (fun row hr hE => late_row (h row hr) hE hk (σ := fun p q => hazSize p q b) (fun p => by simp [hazSize]) (fun p q hp hpq => hazSize_pos hp hpq hb)
    fun p q r _ _ _ => by unfold hazSize; ring) h0

lemma g_early_at_best (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {b k : ℝ} (hk : 0 < k) (h0 : gRateSum rows b k = 0) : ∃ row ∈ rows, ∃ e, Row.EarlyAt e row :=
  some_early hs (F := fun row => row.gRate b k) (fun row hr hE => late_row (h row hr) hE hk (σ := fun p q => ageSize p q b) (fun p => ageSize_self p b) (fun p q _ hpq => ageSize_pos hpq b)
    fun p q r _ hpq hqr => ageSize_add hpq hqr b) h0

/-- **At a best rate the likelihood of a Weibull bends down**, if some row says something. -/
theorem best_bends (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) (h0 : rateSum rows b k = 0) : 0 < bendSum rows b k :=
  bendSum_pos_early h (early_at_best h hs hb hk h0) hb hk

/-- The same for a Gompertz, at a `b` of any sign. -/
theorem g_best_bends (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) (b : ℝ) {k : ℝ} (hk : 0 < k) (h0 : gRateSum rows b k = 0) : 0 < gBendSum rows b k :=
  gBendSum_pos_early h (g_early_at_best h hs hk h0) b hk

/-- Where the slope in the log of the rate is above 0 at one rate and below 0 at a higher one, the highest value is not below any value. -/
lemma under_highest (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {b c₁ c₂ : ℝ} (hb : 0 < b) (hc : c₁ ≤ c₂) (h1 : 0 < rateSum rows b (exp c₁)) (h2 : rateSum rows b (exp c₂) < 0) (c : ℝ) :
    (sumRows rows fun row => row.valueAt b (exp c)) ≤ highest rows b := by
  have cont : ContinuousOn (fun c => rateSum rows b (exp c)) (Icc c₁ c₂) := fun x _ =>
    (hasDeriv_sumRows (F := fun row x => row.inRate b (exp x)) (F' := fun row x => row.rateTwice b (exp x)) fun row hr => hasDeriv_inRate_log (h row hr) hb (exp_pos x) rfl).continuousAt.continuousWithinAt
  obtain ⟨c₀, -, e⟩ := intermediate_value_Icc' hc cont (show (0:ℝ) ∈ Icc _ _ from ⟨h2.le, h1.le⟩)
  simp only at e
  rw [highest_at h hs hb e]
  rcases eq_or_ne c c₀ with rfl | ne
  · exact le_rfl
  · exact ((best_rate h hs hb e).1 c ne).le

lemma g_under_highest (h : ∀ row ∈ rows, row.Legal) {b c₁ c₂ : ℝ} (hc : c₁ ≤ c₂) (h1 : 0 < gRateSum rows b (exp c₁)) (h2 : gRateSum rows b (exp c₂) < 0) (c : ℝ) :
    (sumRows rows fun row => row.gValue b (exp c)) ≤ gHighest rows b := by
  have cont : ContinuousOn (fun c => gRateSum rows b (exp c)) (Icc c₁ c₂) := fun x _ =>
    (hasDeriv_sumRows (F := fun row x => row.gRate b (exp x)) (F' := fun row x => row.gRateTwice b (exp x)) fun row hr => g_rate_log (h row hr) (exp_pos x) rfl).continuousAt.continuousWithinAt
  obtain ⟨c₀, -, e⟩ := intermediate_value_Icc' hc cont (show (0:ℝ) ∈ Icc _ _ from ⟨h2.le, h1.le⟩)
  simp only at e
  have d := hasDeriv_sumRows (F := fun row x => row.gValue b (x * exp c₀)) (F' := fun row x => row.gRate b (x * exp c₀) / x) (b := 1) fun row hr => (Row.hasDeriv_gRateIn (h row hr) (exp_pos c₀) one_pos).1
  simp only [one_mul, div_one] at d
  rw [show (sumRows rows fun row => row.gRate b (exp c₀)) = 0 from e] at d
  rw [← gompLogLik_eq h b (exp_pos c)]
  refine le_csSup ⟨sumRows rows fun row => row.gValue b (exp c₀), ?_⟩ ⟨exp c, exp_pos c, rfl⟩
  rintro _ ⟨k, hk, rfl⟩
  have hk : 0 < k := hk
  simp only
  rw [gompLogLik_eq h b hk]
  have := tangent_above (gomp_conc h b (exp_pos c₀)) one_pos (div_pos hk (exp_pos c₀)) d
  simpa [(exp_pos c₀).ne'] using this

/-- On either side of a best rate of a Gompertz the slope in the rate has its sign. -/
lemma g_signs (h : ∀ row ∈ rows, row.Legal) (hE : ∃ row ∈ rows, ∃ e, Row.EarlyAt e row) {b c₀ : ℝ} (h0 : gRateSum rows b (exp c₀) = 0) :
    (∀ c, c < c₀ → 0 < gRateSum rows b (exp c)) ∧ ∀ c, c₀ < c → gRateSum rows b (exp c) < 0 := by
  have is : ∀ c, gRateSum rows b (exp c) = SolvedManyPeaksBend.inRate (gTwo rows) (b, exp c) * exp c := fun c => (gRate_rows h b (exp_pos c)).symm
  have z : SolvedManyPeaksBend.inRate (gTwo rows) (b, exp c₀) = 0 := by rw [is] at h0; exact (mul_eq_zero.mp h0).resolve_right (exp_pos _).ne'
  have anti : StrictAntiOn (fun k => SolvedManyPeaksBend.inRate (gTwo rows) (b, k)) (Ioi 0) := by
    refine strictAntiOn_of_deriv_neg (convex_Ioi 0) (fun k hk => (gTwo_deriv h (mem_gDomain hk)).2.continuousAt.continuousWithinAt) fun k hk => ?_
    rw [interior_Ioi] at hk
    rw [(gTwo_deriv h (mem_gDomain hk)).2.deriv]
    exact gomp_bends_down_early h hE (le_of_lt hk) (mem_gDomain hk)
  refine ⟨fun c hc => ?_, fun c hc => ?_⟩
  · rw [is]; have := anti (mem_Ioi.mpr (exp_pos c)) (mem_Ioi.mpr (exp_pos c₀)) (exp_lt_exp.mpr hc)
    simp only [z] at this; exact mul_pos this (exp_pos _)
  · rw [is]; have := anti (mem_Ioi.mpr (exp_pos c₀)) (mem_Ioi.mpr (exp_pos c)) (exp_lt_exp.mpr hc)
    simp only [z] at this; exact mul_neg_of_neg_of_pos this (exp_pos _)

end Surpyval.CountingPeaksRidgeBest

#print axioms Surpyval.CountingPeaksRidgeBest.best_bends
#print axioms Surpyval.CountingPeaksRidgeBest.g_best_bends
