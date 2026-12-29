import SurpyvalProofs.TruncatedRegressionsOnePeak
import SurpyvalProofs.TruncatedRegressionsBounds
import SurpyvalProofs.PhOneCurveRows

/-!
# Accelerated failure time

The paragraph on accelerated failure time of `docs/proofs/ph_one_curve.rst`: a Weibull has at each shape the regressions of proportional hazards (`weibull_accelerated`), and a LogLogistic without windows has one curve in the spread (`loglogistic_accelerated_concave`, `loglogistic_accelerated_best_iff`, `loglogistic_accelerated_one_curve`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.PhOneCurveAft

open Surpyval.TruncatedRegressions Surpyval.GeneralLogConcave

/-! ## The Weibull -/

/-- **Accelerated failure time** in ph_one_curve.rst, the Weibull: with the scale `e^(x'c)` for each unit the log-likelihood at the shape `β` is that of proportional hazards at `k = -β c`, which is one to one with `c`. -/
theorem weibull_accelerated {p : ℕ} (rows : List (PHRow p)) {β : ℝ} (hb : 0 < β) :
    (∀ c : ℝ × (Fin p → ℝ), (rows.map fun r => r.row.logLik (exp (c.1 + c.2 ⬝ᵥ r.z)) β).sum = linLik rows β (-β • c)) ∧ Function.Bijective fun c : ℝ × (Fin p → ℝ) => -β • c := by
  have b0 : -β ≠ 0 := by linarith
  refine ⟨fun c => congrArg List.sum (List.map_congr_left fun r _ => ?_), (Homeomorph.smulOfNeZero (-β) b0).bijective⟩
  have e : (-β • c).1 + (-β • c).2 ⬝ᵥ r.z = -β * (c.1 + c.2 ⬝ᵥ r.z) := by
    simp only [Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul]; ring
  show _ = r.row.inLogRate β ((-β • c).1 + (-β • c).2 ⬝ᵥ r.z)
  rw [e, Row.inLogRate, scaleAt, ← exp_mul]
  congr 2
  field_simp

/-! ## The LogLogistic without windows -/

variable {ι : Type*} [Fintype ι] {p : ℕ} {rows : ι → LineRow} {x : ι → Fin p → ℝ}

/-- The log-likelihood of a LogLogistic regression in accelerated failure time: the log age of unit `i` is logistic with the place `x_i'c` and the spread `σ`. -/
noncomputable def logisticLik (rows : ι → LineRow) (x : ι → Fin p → ℝ) (σ : ℝ) (c : Fin p → ℝ) : ℝ := lawLik logisF TruncatedRegressions.logisDens rows x (-σ⁻¹ • c, σ⁻¹)

/-- With the predictor `-m/σ` and the shape `1/σ` a log age `v` has `z = (v - m) / σ`. -/
lemma place_and_spread (z c : Fin p → ℝ) (σ v : ℝ) : z ⬝ᵥ (-σ⁻¹ • c) + σ⁻¹ * v = (v - z ⬝ᵥ c) / σ := by
  rw [dotProduct_smul, smul_eq_mul]; ring

/-- For any law of the kind without windows: strictly concave in the coefficients at a held shape. -/
lemma held_strict {F g ψ : ℝ → ℝ} (h : Peaked F g ψ) (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hw : ∀ i, (rows i).l = ⊥ ∧ (rows i).r = ⊤) (hrank : LawFullRank x) {b : ℝ} (hb : 0 < b) :
    StrictConcaveOn ℝ univ fun k => lawLik F g rows x (k, b) := by
  refine ⟨convex_univ, fun k _ k' _ hne s t hs ht hst => ?_⟩
  obtain ⟨j, hj⟩ : ∃ i, x i ⬝ᵥ k ≠ x i ⬝ᵥ k' := by
    by_contra hcon
    push Not at hcon
    exact hne (sub_eq_zero.1 (hrank _ fun i => by rw [dotProduct_sub, hcon i, sub_self]))
  have b' : s * b + t * b = b := by rw [← add_mul, hst, one_mul]
  have e : ∀ i, (s • (x i ⬝ᵥ k, b) + t • (x i ⬝ᵥ k', b) : ℝ × ℝ) = (x i ⬝ᵥ (s • k + t • k'), b) := fun i => by
    ext
    · simp [dotProduct_add, dotProduct_smul]
    · simpa using b'
  have le : ∀ i, s * ((rows i).n * rowTerm F g (rows i) (x i ⬝ᵥ k) b) + t * ((rows i).n * rowTerm F g (rows i) (x i ⬝ᵥ k') b) ≤ (rows i).n * rowTerm F g (rows i) (x i ⬝ᵥ (s • k + t • k')) b := fun i => by
    have := (no_window_concave h (hr i) (hw i)).1.2 (x := (x i ⬝ᵥ k, b)) hb (y := (x i ⬝ᵥ k', b)) hb hs.le ht.le hst
    rw [e] at this
    simp only [smul_eq_mul] at this
    nlinarith [mul_le_mul_of_nonneg_left this (hr i).1.le]
  have lt : s * ((rows j).n * rowTerm F g (rows j) (x j ⬝ᵥ k) b) + t * ((rows j).n * rowTerm F g (rows j) (x j ⬝ᵥ k') b) < (rows j).n * rowTerm F g (rows j) (x j ⬝ᵥ (s • k + t • k')) b := by
    obtain ⟨v, hv⟩ := has_end (hr j) (hsay j) (hw j)
    have := (no_window_concave h (hr j) (hw j)).2 (x j ⬝ᵥ k, b) hb (x j ⬝ᵥ k', b) hb (Or.inl ⟨v, hv, fun he => hj (by simpa using he)⟩) s t hs ht hst
    rw [e] at this
    simp only at this
    nlinarith [mul_lt_mul_of_pos_left this (hr j).1]
  simp only [lawLik, smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_lt_sum (fun i _ => le i) ⟨j, Finset.mem_univ _, lt⟩

lemma turn {σ : ℝ} (hs : 0 < σ) : Function.Bijective fun c : Fin p → ℝ => -σ⁻¹ • c :=
  (Homeomorph.smulOfNeZero (-σ⁻¹) (neg_ne_zero.2 (inv_pos.2 hs).ne')).bijective

/-- **Accelerated failure time** in ph_one_curve.rst, the LogLogistic without windows: at each spread the log-likelihood is strictly concave in the coefficients of the place, for covariates of full rank. -/
theorem loglogistic_accelerated_concave (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hw : ∀ i, (rows i).l = ⊥ ∧ (rows i).r = ⊤) (hrank : LawFullRank x) {σ : ℝ} (hs : 0 < σ) :
    StrictConcaveOn ℝ univ (logisticLik rows x σ) := by
  have H := held_strict (rows := rows) (x := x) logistic_peaked hr hsay hw hrank (inv_pos.2 hs)
  refine ⟨convex_univ, fun c _ c' _ hne s t h1 h2 h3 => ?_⟩
  have := H.2 (mem_univ (-σ⁻¹ • c)) (mem_univ (-σ⁻¹ • c')) (fun he => hne ((turn hs).1 he)) h1 h2 h3
  have e : s • (-σ⁻¹ • c) + t • (-σ⁻¹ • c') = -σ⁻¹ • (s • c + t • c') := by rw [smul_add, smul_comm s, smul_comm t]
  rw [e] at this
  exact this

/-- **Accelerated failure time** in ph_one_curve.rst, the LogLogistic without windows: at a spread there is a highest point if and only if no `κ ≠ 0` has `x'κ ≥ 0` for each row that starts inside and `x'κ ≤ 0` for each that ends inside. -/
theorem loglogistic_accelerated_best_iff (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hw : ∀ i, (rows i).l = ⊥ ∧ (rows i).r = ⊤) (hrank : LawFullRank x) {σ : ℝ} (hs : 0 < σ) :
    (∃ c, ∀ c', logisticLik rows x σ c' ≤ logisticLik rows x σ c) ↔ ∀ κ : Fin p → ℝ, (∀ i, ((rows i).StartsInside → 0 ≤ x i ⬝ᵥ κ) ∧ ((rows i).EndsInside → x i ⬝ᵥ κ ≤ 0)) → κ = 0 := by
  have H := held_best_iff (rows := rows) (x := x) logis_tame hr hsay hw hrank (inv_pos.2 hs)
  have a : (∃ c, ∀ c', logisticLik rows x σ c' ≤ logisticLik rows x σ c) ↔ ∃ k, IsBestAt logisF TruncatedRegressions.logisDens rows x σ⁻¹ k := by
    constructor
    · rintro ⟨c, hc⟩
      refine ⟨-σ⁻¹ • c, fun k' => ?_⟩
      obtain ⟨c', rfl⟩ := (turn hs).2 k'
      exact hc c'
    · rintro ⟨k, hk⟩
      obtain ⟨c, rfl⟩ := (turn hs).2 k
      exact ⟨c, fun c' => hk _⟩
  rw [a]
  refine Iff.trans H ?_
  constructor
  · intro hno κ hκ
    by_contra h0
    refine hno ⟨-κ, fun i => ⟨fun h1 => ?_, fun h1 => ?_⟩, ?_⟩
    · rw [dotProduct_neg]; linarith [(hκ i).1 h1]
    · rw [dotProduct_neg]; linarith [(hκ i).2 h1]
    · by_contra hcon
      push Not at hcon
      exact h0 (neg_eq_zero.1 (hrank _ hcon))
  · rintro hno ⟨κ, h1, i, hi⟩
    have := hno (-κ) fun i => ⟨fun h2 => by rw [dotProduct_neg]; linarith [(h1 i).1 h2], fun h2 => by rw [dotProduct_neg]; linarith [(h1 i).2 h2]⟩
    exact hi (by rw [neg_eq_zero.1 this, dotProduct_zero])

lemma logisticLik_continuous (hr : ∀ i, (rows i).Legal) : ContinuousOn (fun q : ℝ × (Fin p → ℝ) => logisticLik rows x q.1 q.2) (Ioi 0 ×ˢ univ) := by
  intro q hq
  have s0 : 0 < q.1 := hq.1
  have i0 : 0 < q.1⁻¹ := inv_pos.2 s0
  have c1 : ContinuousAt (fun q : ℝ × (Fin p → ℝ) => (-q.1⁻¹ • q.2, q.1⁻¹)) q :=
    ((continuousAt_fst.inv₀ s0.ne').neg.smul continuousAt_snd).prodMk (continuousAt_fst.inv₀ s0.ne')
  have c2 : ContinuousAt (lawLik logisF TruncatedRegressions.logisDens rows x) (-q.1⁻¹ • q.2, q.1⁻¹) := lawLik_continuousAt logistic_peaked.toLogConcaveLaw hr i0
  have : ContinuousAt (fun q : ℝ × (Fin p → ℝ) => lawLik logisF TruncatedRegressions.logisDens rows x (-q.1⁻¹ • q.2, q.1⁻¹)) q := ContinuousAt.comp (f := fun q : ℝ × (Fin p → ℝ) => (-q.1⁻¹ • q.2, q.1⁻¹)) c2 c1
  exact this.continuousWithinAt

/-- **Accelerated failure time** in ph_one_curve.rst, the LogLogistic without windows: one curve in the spread. The peaks in the spread and the coefficients are one to one with those of the highest log-likelihood at each spread. -/
theorem loglogistic_accelerated_one_curve (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hw : ∀ i, (rows i).l = ⊥ ∧ (rows i).r = ⊤) (hrank : LawFullRank x) :
    BijOn Prod.fst {q : ℝ × (Fin p → ℝ) | IsPeakOf (fun q : ℝ × (Fin p → ℝ) => logisticLik rows x q.1 q.2) (Ioi 0 ×ˢ univ) q}
      {σ | IsPeakOf (highCurve (logisticLik rows x) univ) (curveSet (logisticLik rows x) (Ioi 0) univ) σ} := by
  exact peaks_bijOn_highCurve isOpen_Ioi isOpen_univ (logisticLik_continuous hr) fun σ hs => loglogistic_accelerated_concave hr hsay hw hrank hs

end Surpyval.PhOneCurveAft

#print axioms Surpyval.PhOneCurveAft.weibull_accelerated
#print axioms Surpyval.PhOneCurveAft.loglogistic_accelerated_concave
#print axioms Surpyval.PhOneCurveAft.loglogistic_accelerated_best_iff
#print axioms Surpyval.PhOneCurveAft.loglogistic_accelerated_one_curve
