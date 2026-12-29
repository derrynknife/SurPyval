import SurpyvalProofs.SolvedGompertzRate
import SurpyvalProofs.SolvedGompertzPieces
import SurpyvalProofs.SolvedGompertzRight
import SurpyvalProofs.SolvedManyPeaksPieces
import SurpyvalProofs.GompertzStrip

/-!
# The ceilings of the pieces that the package works out for a Gompertz

`docs/proofs/solved_gompertz.rst`, Theorem 1, with the ceilings of the package and not those of Lemma 1: Theorem 10a of the counting page along a line in the log of the rate with Lemma 4 (`GLineBound`), or Lemma 3 where it is lower (`GZeroBound`). `gPieceCeiling` is the least number that these show, and infinite where
they show none; `asReal` puts a number for infinity, as in `SolvedManyPeaksPieces.lean`, whose proof this follows. No value on a piece is above it (`gPieceCeiling_above`), and as pieces shrink to a shape it tends to no more than Theorem 1 allows (`gPieceCeiling_serves`), at every shape, 0 and those below it among them.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzPackage

open SolvedGompertzRows SolvedGompertzCeiling SolvedGompertzNumbers SolvedGompertzPieces SolvedGompertzRate SolvedGompertzRight SolvedManyPeaksCeiling SolvedManyPeaksBest SolvedManyPeaksBend SolvedManyPeaksRows SolvedManyPeaksZero SolvedManyPeaksRate
open SolvedManyPeaksPieces (asReal asReal_ge least_near rows_near shareBend_zero)
open SolvedManyPeaksRanges (bendSum_pos)

variable {rows : List Row}

/-! ## The slopes of `GompertzStrip.lean` are those of the stretched rows -/

lemma ageSize_span {p q : ℝ} (h : p ≤ q) (b : ℝ) : ageSize p q b = spanOf p q b := by
  rw [ageSize_is, spanOf, ← intervalIntegral.integral_eq_sub_of_hasDerivAt (fun y _ => grown_deriv b y) ((by fun_prop : Continuous fun y => exp (b * y)).intervalIntegrable _ _), intervalIntegral.integral_of_le h,
    MeasureTheory.integral_Ioc_eq_integral_Ioo]

lemma ageTilt_mean {p q : ℝ} (h : p < q) (b : ℝ) : ageTilt p q b = meanOf 0 p q b := by
  have e : ageSize p q = mom 0 0 p q := by funext b; rw [ageSize_span h.le, mom_zero]; simp
  have d := hasDeriv_ageSize h b
  rw [e] at d
  have := d.unique (mom_deriv 0 0 p q b)
  unfold meanOf; rw [eq_div_iff (mom_pos 0 h b).ne', mul_comm]; exact this

lemma ageSpread_var {p q : ℝ} (h : p < q) (b : ℝ) : ageSpread p q b = varOf 0 p q b :=
  (hasDeriv_ageTilt h b).unique ((mean_deriv 0 h b).congr_of_eventuallyEq (Eventually.of_forall fun b => ageTilt_mean h b))

lemma row_ends {row : Row} (h : row.Legal) : row.l ≤ row.aliveAt ∧ (∀ q : ℝ, row.goneBy = q → row.aliveAt < q) ∧ ∀ r : ℝ, row.r = r → row.l < r := by
  obtain ⟨-, -, hla, hag, hlr, -⟩ := row.parts h
  exact ⟨hla, fun q hq => WithTop.coe_lt_coe.mp (hq ▸ hag), fun r hr => WithTop.coe_lt_coe.mp (hr ▸ hlr)⟩

lemma gValue_is {row : Row} (h : row.Legal) (b k : ℝ) : row.gValue b k = (stretched b row).valueAt 1 k + b * (row.n * (row.exact * row.aliveAt)) ∧ row.gRate b k = (stretched b row).inRate 1 k := by
  obtain ⟨e1, e2, e3, e4, e5, e6⟩ := stretched_parts b row
  obtain ⟨p1, p2, p3⟩ := row_ends h
  unfold Row.gValue Row.gRate Row.valueAt Row.inRate
  simp only [e1, e2, e3, e4, e5, e6, onEnd_age, span_haz, ageSize_span p1]
  have a1 : onEnd (fun q => log (1 - exp (-(k * ageSize row.aliveAt q b)))) row.goneBy = onEnd (fun q => log (1 - exp (-(k * spanOf row.aliveAt q b)))) row.goneBy := onEnd_congr fun q hq => by rw [ageSize_span (p2 q hq).le]
  have a2 : onEnd (fun q => log (1 - exp (-(k * ageSize row.l q b)))) row.r = onEnd (fun q => log (1 - exp (-(k * spanOf row.l q b)))) row.r := onEnd_congr fun q hq => by rw [ageSize_span (p3 q hq).le]
  have a3 : onEnd (fun q => etaOf (k * ageSize row.aliveAt q b)) row.goneBy = onEnd (fun q => etaOf (k * spanOf row.aliveAt q b)) row.goneBy := onEnd_congr fun q hq => by rw [ageSize_span (p2 q hq).le]
  have a4 : onEnd (fun q => etaOf (k * ageSize row.l q b)) row.r = onEnd (fun q => etaOf (k * spanOf row.l q b)) row.r := onEnd_congr fun q hq => by rw [ageSize_span (p3 q hq).le]
  rw [a1, a2, a3, a4]
  exact ⟨by ring, rfl⟩

lemma gValues_is (h : ∀ row ∈ rows, row.Legal) (b : ℝ) {k : ℝ} (hk : 0 < k) : (sumRows rows fun row => row.gValue b k) = gLik rows b k := by
  rw [lik_values h b hk]
  unfold sumRows sumAges
  rw [List.map_map, ← List.sum_map_mul_left, ← List.sum_map_add]
  exact congrArg _ (List.map_congr_left fun row hr => (gValue_is (h row hr) b k).1)

lemma gRates_is (h : ∀ row ∈ rows, row.Legal) (b : ℝ) {k : ℝ} (hk : 0 < k) : (sumRows rows fun row => row.gRate b k) = inRate (gTwo rows) (b, k) * k := by
  rw [← gRateSum_is h b hk]
  unfold gRateSum sumRows
  rw [List.map_map]
  exact congrArg _ (List.map_congr_left fun row hr => (gValue_is (h row hr) b k).2)

/-! ## The bounds -/

open Classical in
/-- Theorem 10a of the counting page with Lemma 4 for a Gompertz: as `LineBound` of `SolvedManyPeaksPieces.lean`, with the age for its log, on any stretch of shapes. -/
def GLineBound (rows : List Row) (x y V : ℝ) : Prop :=
  ∃ (m c φ Ap Am M s f μ : ℝ) (most least : Row → ℝ), m ∈ Icc x y ∧ 0 ≤ Ap ∧ 0 ≤ Am ∧ (sumRows rows fun row => row.gAlong φ m (exp c)) ≤ Ap ∧ (-Am ≤ sumRows rows fun row => row.gAlong φ m (exp c)) ∧
    (∀ b ∈ Icc x y, (sumRows rows fun row => row.gBends φ b (lineK c φ m b)) ≤ M) ∧ (∀ b ∈ Icc x y, |sumRows rows fun row => row.gRate b (lineK c φ m b)| ≤ s) ∧
    (∀ b ∈ Icc x y, ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → lineK c φ m b * spanOf row.aliveAt q b ≤ most row) ∧
    (∀ b ∈ Icc x y, ∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < least row ∧ least row ≤ lineK c φ m b * spanOf row.l r b) ∧ 0 < μ ∧
    μ ≤ (sumRows rows fun row => if row.exact = 1 ∨ row.goneBy ≠ ⊤ then Row.leastBend row f (most row) (least row) else 0) ∧ s ≤ f * μ ∧
    V = (sumRows rows fun row => row.gValue m (exp c)) + max (sideRise Ap M (y - m)) (sideRise Am M (m - x)) + s ^ 2 / (2 * μ)

/-- Lemma 3 for a Gompertz: no unit is known to have failed in a window without an end, `g` is at least the slope in the rate at the rate 0 all over the piece, and `V` is the best limit `B`, or that and `g ^ 2 / (2 μ)`. -/
def GZeroBound (rows : List Row) (best : EReal) (x y V : ℝ) : Prop :=
  openFound rows = 0 ∧ ∃ B g : ℝ, best = B ∧ (∀ b ∈ Icc x y, inRate (gTwo rows) (b, 0) ≤ g) ∧
    ((g ≤ 0 ∧ V = B) ∨ ∃ (K : ℝ) (E₁ E₂ : Row → ℝ), 0 < K ∧ (∀ b ∈ Icc x y, ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → spanOf row.aliveAt q b ≤ E₁ row) ∧
      (∀ b ∈ Icc x y, ∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < E₂ row ∧ E₂ row ≤ spanOf row.l r b) ∧ 0 < g ∧ g ≤ K * zeroBend rows K E₁ E₂ ∧ V = B + g ^ 2 / (2 * zeroBend rows K E₁ E₂))

/-- The ceiling of a piece: the least of these. -/
noncomputable def gPieceCeiling (rows : List Row) (best : EReal) (x y : ℝ) : EReal := sInf {V | ∃ V' : ℝ, (GLineBound rows x y V' ∨ GZeroBound rows best x y V') ∧ V = V'}

lemma gLine_above (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {x y V b : ℝ} (hV : GLineBound rows x y V) (hb : b ∈ Icc x y) : gHighest rows b ≤ V := by
  classical
  obtain ⟨m, c, φ, Ap, Am, M, s, f, μ, most, least, hm, hAp0, hAm0, hAp, hAm, hM, hs, hmost, hleast, hμ, hμ', hsf, rfl⟩ := hV
  have em : lineK c φ m m = exp c := by simp [lineK]
  have h1 := below_parabola (G := fun b => sumRows rows fun row => row.gValue b (lineK c φ m b)) (G' := fun b => sumRows rows fun row => row.gAlong φ b (lineK c φ m b))
    (G'' := fun b => sumRows rows fun row => row.gBends φ b (lineK c φ m b)) (convex_Icc x y) hm hb
    (fun x _ => hasDeriv_sumRows (F := fun row b => row.gValue b (lineK c φ m b)) (F' := fun row b => row.gAlong φ b (lineK c φ m b)) fun row hr =>
      Row.hasDeriv_gValue (h row hr) (hasDeriv_lineK c φ m x) (lineK_pos _ _ _ _))
    (fun x _ => hasDeriv_sumRows (F := fun row b => row.gAlong φ b (lineK c φ m b)) (F' := fun row b => row.gBends φ b (lineK c φ m b)) fun row hr =>
      Row.hasDeriv_gAlong (h row hr) (hasDeriv_lineK c φ m x) (lineK_pos _ _ _ _)) hM
  simp only [em] at h1
  have line : (sumRows rows fun row => row.gValue b (lineK c φ m b)) ≤ (sumRows rows fun row => row.gValue m (exp c)) + max (sideRise Ap M (y - m)) (sideRise Am M (m - x)) := by
    rcases le_total m b with hmb | hbm
    · have h2 := (side_ceiling (M := M) hAp0 hAp (sub_nonneg.mpr hmb) (sub_le_sub_right hb.2 m)).1
      have := le_max_left (sideRise Ap M (y - m)) (sideRise Am M (m - x))
      linarith
    · have h2 := (side_ceiling (M := M) (s := -sumRows rows fun row => row.gAlong φ m (exp c)) hAm0 (by linarith) (sub_nonneg.mpr hbm) (sub_le_sub_left hb.1 m)).1
      have e : (m - b) ^ 2 = (b - m) ^ 2 := by ring
      rw [e] at h2
      have := le_max_right (sideRise Ap M (y - m)) (sideRise Am M (m - x))
      linarith
  have hk := lineK_pos c φ m b
  refine (gHighest_lub h hD b).2 ?_
  rintro _ ⟨k', hk', rfl⟩
  have := gomp_better_rate h b hk (f := f) most least (hmost b hb) (hleast b hb) hμ hμ' (by rw [← gRates_is h b hk]; exact hs b hb) hsf hk'
  rw [← gValues_is h b hk] at this
  linarith

lemma gZero_above (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {best : EReal} (hbest : ∀ b, (b, 0) ∈ gDomain rows → (gTwo rows (b, 0) : EReal) ≤ best) {x y V b : ℝ} (hV : GZeroBound rows best x y V) (hb : b ∈ Icc x y) :
    gHighest rows b ≤ V := by
  obtain ⟨h0, B, g, rfl, hg, hV⟩ := hV
  have le := EReal.coe_le_coe_iff.mp (hbest b (Or.inl h0))
  obtain ⟨z₁, z₂⟩ := gomp_rate_zero h hD h0 b (hg b hb)
  rcases hV with ⟨hg0, rfl⟩ | ⟨K, E₁, E₂, hK, h₁, h₂, hg0, hgK, rfl⟩
  · exact (z₁ hg0).trans le
  · have := z₂ hK (h₁ b hb) (h₂ b hb) hg0 hgK; linarith

/-- No value on a piece is above its ceiling. -/
theorem gPieceCeiling_above (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {best : EReal} (hbest : ∀ b, (b, 0) ∈ gDomain rows → (gTwo rows (b, 0) : EReal) ≤ best) {x y b : ℝ} (hb : b ∈ Icc x y) :
    (gHighest rows b : EReal) ≤ gPieceCeiling rows best x y := by
  refine le_sInf ?_
  rintro _ ⟨V, hV | hV, rfl⟩
  · exact EReal.coe_le_coe_iff.mpr (gLine_above h hD hV hb)
  · exact EReal.coe_le_coe_iff.mpr (gZero_above h hD hbest hV hb)

/-! ## Short pieces, where the best rate is above 0 -/

lemma span_near (p q a : ℝ) : ContinuousAt (fun b => spanOf p q b) a := (span_smooth p q).continuous.continuousAt

lemma bends_near (h : ∀ row ∈ rows, row.Legal) {k : ℝ} (hk : 0 < k) (a : ℝ) : ContinuousAt (fun b => sumRows rows fun row => row.gBends 0 b k) a := by
  refine tendsto_sumRows (F := fun row b => row.gBends 0 b k) fun row hr => ?_
  obtain ⟨p1, p2, p3⟩ := row_ends (h row hr)
  have k0 : ∀ b, HasDerivAt (fun _ : ℝ => k) (k * 0) b := fun b => by simpa using hasDerivAt_const b k
  have sp : ∀ {p q : ℝ}, p < q → ContinuousAt (fun b => ageSpread p q b) a := fun {p q} hpq => by
    have : (fun b => ageSpread p q b) = fun b => (q - p) ^ 2 * shareBend (b * (q - p)) := by funext b; rw [ageSpread_var hpq, var_is 0 hpq]
    rw [this]; exact (continuous_const.mul (shareBend_continuous.comp (continuous_id.mul continuous_const))).continuousAt
  have tl : ∀ {p q : ℝ}, p < q → ContinuousAt (fun b => ageTilt p q b) a := fun hpq => (hasDeriv_ageTilt hpq a).continuousAt
  have sz : ∀ {p q : ℝ}, p < q → ContinuousAt (fun b => ageSize p q b) a := fun hpq => (hasDeriv_ageSize hpq a).continuousAt
  have bp : ∀ {p q : ℝ}, p < q → ContinuousAt (fun b => bendPart (k * ageSize p q b) (0 + ageTilt p q b) (ageSpread p q b)) a := fun {p q} hpq => by
    have z := (sz hpq).const_mul k
    have e : ContinuousAt (fun b => etaOf (k * ageSize p q b)) a := (hasDeriv_gEta (k0 a) hk hpq).continuousAt
    unfold bendPart
    exact (e.mul (sp hpq)).add ((e.mul ((continuousAt_const.sub z).sub e)).mul ((continuousAt_const.add (tl hpq)).pow 2))
  have onE : ∀ {F : ℝ → ℝ → ℝ} {q : WithTop ℝ}, (∀ x : ℝ, q = x → ContinuousAt (F x) a) → ContinuousAt (fun b => onEnd (fun x => F x b) q) a := fun {F q} hF => by
    induction q with
    | top => exact continuousAt_const
    | coe q => exact hF q rfl
  have c₀ : ContinuousAt (fun b => k * ageSize row.l row.aliveAt b * ((0 + ageTilt row.l row.aliveAt b) ^ 2 + ageSpread row.l row.aliveAt b)) a := by
    rcases p1.eq_or_lt with e | e
    · rw [← e]; simp only [ageSize_self, mul_zero, zero_mul]; exact continuousAt_const
    · have c₁ := (sz e).const_mul k
      have c₂ : ContinuousAt (fun b => 0 + ageTilt row.l row.aliveAt b) a := continuousAt_const.add (tl e)
      exact c₁.mul ((c₂.pow 2).add (sp e))
  have c₁ : ContinuousAt (fun b => onEnd (fun q => bendPart (k * ageSize row.aliveAt q b) (0 + ageTilt row.aliveAt q b) (ageSpread row.aliveAt q b)) row.goneBy) a :=
    onE (F := fun q b => bendPart (k * ageSize row.aliveAt q b) (0 + ageTilt row.aliveAt q b) (ageSpread row.aliveAt q b)) fun q hq => bp (p2 q hq)
  have c₂ : ContinuousAt (fun b => onEnd (fun r => bendPart (k * ageSize row.l r b) (0 + ageTilt row.l r b) (ageSpread row.l r b)) row.r) a :=
    onE (F := fun r b => bendPart (k * ageSize row.l r b) (0 + ageTilt row.l r b) (ageSpread row.l r b)) fun r hr => bp (p3 r hr)
  exact ((c₀.neg.add c₁).sub c₂).const_mul row.n

/-- **Short pieces about a shape with a best rate above 0** have a ceiling of the first kind that is next to `ℓ*` there. -/
lemma gLine_tends (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a k : ℝ} (hk : 0 < k) (h0 : inRate (gTwo rows) (a, k) = 0) (hv : gHighest rows a = gLik rows a k) {η : ℝ} (hη : 0 < η) :
    ∃ δ > 0, ∀ x y, x < y → a - δ < x → y < a + δ → ∃ V, GLineBound rows x y V ∧ V ≤ gHighest rows a + η := by
  classical
  have hs := all_legal h a
  have hB := bendSum_pos hs (apart_same hD a) one_pos hk
  obtain ⟨t, t0, t1, hleast⟩ := least_near hs (apart_same hD a) one_pos hk
  set μ := bendSum (rows.map (stretched a)) 1 k / 2 with hμ
  have μ0 : 0 < μ := half_pos hB
  set most : Row → ℝ := fun row => onEnd (fun q => (1 + t) * (k * spanOf row.aliveAt q a)) row.goneBy
  set least : Row → ℝ := fun row => onEnd (fun r => (1 - t) * (k * spanOf row.l r a)) row.r
  have hleast' : μ < sumRows rows fun row => if row.exact = 1 ∨ row.goneBy ≠ ⊤ then Row.leastBend row t (most row) (least row) else 0 := by
    refine hleast.trans_le (le_of_eq (sum_same _ _ a fun row => ?_))
    obtain ⟨e1, e2, e3, e4, e5, e6⟩ := stretched_parts a row
    simp only [Row.leastBend, most, least, e1, e2, e3, e4, e5, e6, onEnd_age, span_haz, ageOf_top, ne_eq]
  set s := min (t * μ) (min 1 (μ * η / 2)) with hs'
  have s0 : 0 < s := lt_min (mul_pos t0 μ0) (lt_min one_pos (by positivity))
  have s1 : s ≤ t * μ := min_le_left _ _
  have s2 : s ≤ 1 := (min_le_right _ _).trans (min_le_left _ _)
  have s3 : s ≤ μ * η / 2 := (min_le_right _ _).trans (min_le_right _ _)
  have gain : s ^ 2 / (2 * μ) ≤ η / 4 := by
    rw [div_le_iff₀ (by positivity)]
    have : s ^ 2 ≤ s := by nlinarith
    linarith
  set A := |sumRows rows fun row => row.gAlong 0 a k| + 1
  set M := |sumRows rows fun row => row.gBends 0 a k| + 1
  have A0 : 0 < A := by positivity
  have M0 : 0 < M := by positivity
  have k0 : HasDerivAt (fun _ : ℝ => k) (k * 0) a := by simpa using hasDerivAt_const a k
  have e₁ : ∀ᶠ b in 𝓝 a, |sumRows rows fun row => row.gRate b k| < s := by
    have c := (hasDeriv_sumRows (rows := rows) (F := fun row b => row.gRate b k) (F' := fun row b => row.gRateMoves 0 b k) fun row hr => Row.hasDeriv_gRate (k := fun _ => k) (h row hr) k0 hk).continuousAt
    exact c.abs.eventually (gt_mem_nhds (by beta_reduce; rw [gRates_is h a hk, h0, zero_mul, abs_zero]; exact s0))
  have e₂ : ∀ᶠ b in 𝓝 a, |sumRows rows fun row => row.gAlong 0 b k| < A := by
    have c := (hasDeriv_sumRows (rows := rows) (F := fun row b => row.gAlong 0 b k) (F' := fun row b => row.gBends 0 b k) fun row hr => Row.hasDeriv_gAlong (k := fun _ => k) (h row hr) k0 hk).continuousAt
    exact c.abs.eventually (gt_mem_nhds (lt_add_one _))
  have e₃ : ∀ᶠ b in 𝓝 a, |sumRows rows fun row => row.gBends 0 b k| < M := (bends_near h hk a).abs.eventually (gt_mem_nhds (lt_add_one _))
  have e₄ : ∀ᶠ b in 𝓝 a, (sumRows rows fun row => row.gValue b k) < gHighest rows a + η / 4 := by
    have c := (hasDeriv_sumRows (rows := rows) (F := fun row b => row.gValue b k) (F' := fun row b => row.gAlong 0 b k) fun row hr => Row.hasDeriv_gValue (k := fun _ => k) (h row hr) k0 hk).continuousAt
    exact c.eventually (gt_mem_nhds (by beta_reduce; rw [gValues_is h a hk, hv]; linarith))
  have e₅ : ∀ᶠ b in 𝓝 a, ∀ row ∈ rows, (∀ q : ℝ, row.goneBy = q → k * spanOf row.aliveAt q b ≤ most row) ∧ ∀ r : ℝ, row.r = r → 0 < least row ∧ least row ≤ k * spanOf row.l r b := by
    refine rows_near fun row hr => ?_
    obtain ⟨-, p2, p3⟩ := row_ends (h row hr)
    refine Filter.Eventually.and ?_ ?_
    · simp only [most]
      generalize row.goneBy = q at *
      induction q with
      | top => exact Eventually.of_forall fun b q hq => absurd hq.symm (WithTop.coe_ne_top)
      | coe q =>
        have hz := mul_pos hk (span_pos (p2 q rfl) a)
        have := ((span_near row.aliveAt q a).const_mul k).eventually (gt_mem_nhds (show k * spanOf row.aliveAt q a < (1 + t) * (k * spanOf row.aliveAt q a) by nlinarith))
        filter_upwards [this] with b hb q' hq
        obtain rfl := WithTop.coe_injective hq
        exact hb.le
    · simp only [least]
      generalize row.r = r at *
      induction r with
      | top => exact Eventually.of_forall fun b q hq => absurd hq.symm (WithTop.coe_ne_top)
      | coe r =>
        have hz := mul_pos hk (span_pos (p3 r rfl) a)
        have := ((span_near row.l r a).const_mul k).eventually (lt_mem_nhds (show (1 - t) * (k * spanOf row.l r a) < k * spanOf row.l r a by nlinarith))
        filter_upwards [this] with b hb r' hr'
        obtain rfl := WithTop.coe_injective hr'
        exact ⟨mul_pos (by linarith) hz, hb.le⟩
  obtain ⟨δ, hδ, near⟩ := Metric.eventually_nhds_iff.mp (e₁.and (e₂.and (e₃.and (e₄.and e₅))))
  refine ⟨min δ (min 1 (η / (4 * (A + M)))), lt_min hδ (lt_min one_pos (by positivity)), fun x y hxy h₁ h₂ => ?_⟩
  set d := min δ (min 1 (η / (4 * (A + M)))) with hd
  have d1 : d ≤ δ := min_le_left _ _
  have d2 : d ≤ 1 := (min_le_right _ _).trans (min_le_left _ _)
  have d3 : d * (4 * (A + M)) ≤ η := by rw [← le_div_iff₀ (by positivity)]; exact (min_le_right _ _).trans (min_le_right _ _)
  have ek : exp (log k) = k := exp_log hk
  have line : ∀ m b, lineK (log k) 0 m b = k := fun m b => by simp [lineK, ek]
  have inn : ∀ b ∈ Icc x y, dist b a < δ := fun b hb => by rw [Real.dist_eq, abs_lt]; constructor <;> linarith [hb.1, hb.2]
  have mm : (x + y) / 2 ∈ Icc x y := ⟨by linarith, by linarith⟩
  have N := fun b (hb : b ∈ Icc x y) => near (inn b hb)
  have lm := abs_lt.mp (N _ mm).2.1
  refine ⟨_, ⟨(x + y) / 2, log k, 0, A, A, M, s, t, μ, most, least, mm, A0.le, A0.le, by rw [ek]; exact lm.2.le, by rw [ek]; exact lm.1.le, fun b hb => ?_, fun b hb => ?_, fun b hb row hr => ?_, fun b hb row hr => ?_, μ0, hleast'.le, s1, rfl⟩, ?_⟩
  · rw [line]; exact (le_abs_self _).trans (N b hb).2.2.1.le
  · rw [line]; exact (N b hb).1.le
  · rw [line]; exact ((N b hb).2.2.2.2 row hr).1
  · rw [line]; exact ((N b hb).2.2.2.2 row hr).2
  · have side : ∀ w, 0 ≤ w → w ≤ d → sideRise A M w ≤ η / 4 := fun w hw hwd => by
      unfold sideRise
      rw [ite_eq_right (fun hc => absurd hc.1 (not_lt.mpr M0.le))]
      have : w * (A + M * w / 2) ≤ d * (A + M) := mul_le_mul hwd (by nlinarith) (by positivity) (hw.trans hwd)
      linarith
    have v := (N _ mm).2.2.2.1
    have := max_le (side (y - (x + y) / 2) (by linarith) (by linarith)) (side ((x + y) / 2 - x) (by linarith) (by linarith))
    rw [ek]; linarith

/-! ## Short pieces, where the best rate is 0 -/

/-- The page's `μ` of Lemma 3 for a small `K = t`, with hazards that are off by the share `t`, is above a number above 0. -/
lemma zero_near (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (h0 : openFound rows = 0) {a : ℝ} (ha : 0 < a) : ∃ Z t, 0 < Z ∧ 0 < t ∧ t < 1 ∧
    Z < zeroBend rows t (fun row => onEnd (fun q => (1 + t) * hazSize row.aliveAt q a) row.goneBy) (fun row => onEnd (fun r => (1 - t) * hazSize row.l r a) row.r) := by
  have closed := each_closed h h0
  have low : (sumRows rows fun row => Row.smoothBend row a 0) < 0 := by
    obtain ⟨-, e, -, ⟨row, hr, he⟩, -⟩ := hD
    exact sum_neg (fun r hr => (bend_at_zero (h r hr) (closed r hr) ha).1) ⟨row, hr, (bend_at_zero (h row hr) (closed row hr) ha).2 ⟨e, he⟩⟩
  let E₁ : ℝ → Row → ℝ := fun t row => onEnd (fun q => (1 + t) * hazSize row.aliveAt q a) row.goneBy
  let E₂ : ℝ → Row → ℝ := fun t row => onEnd (fun r => (1 - t) * hazSize row.l r a) row.r
  have lim : Tendsto (fun t => zeroBend rows t (E₁ t) (E₂ t)) (𝓝[>] 0) (𝓝 (sumRows rows fun row => -Row.smoothBend row a 0)) := by
    unfold zeroBend
    simp only [sums_two]
    refine tendsto_sumRows (F := fun row t => 1 / t ^ 2 * onEnd (fun _ => row.n * chiOf (t * E₂ t row)) row.r - 1 / 12 * onEnd (fun _ => row.n * E₁ t row ^ 2) row.goneBy) fun row hr => ?_
    obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
    have t0 : Tendsto (fun t : ℝ => t) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
    have e : -Row.smoothBend row a 0 = row.n * (1 / 12 * onEnd (fun r => hazSize row.l r a ^ 2) row.r) - 1 / 12 * (row.n * onEnd (fun q => hazSize row.aliveAt q a ^ 2) row.goneBy) := by
      unfold Row.smoothBend
      simp only [zero_mul, shareBend_zero]
      have m : ∀ (F : ℝ → ℝ) (q : WithTop ℝ), onEnd (fun q => F q * (1 / 12)) q = 1 / 12 * onEnd F q := fun F q => by
        induction q with
        | top => simp [onEnd]
        | coe q => simp only [onEnd]; ring
      rw [m, m]; ring
    rw [e]
    refine Tendsto.sub ?_ (Tendsto.const_mul _ ?_)
    · simp only [E₂]
      generalize row.r = r at *
      induction r with
      | top => simp only [onEnd, mul_zero]; exact tendsto_const_nhds
      | coe r =>
        simp only [onEnd]
        have hz := hazSize_pos hl (WithTop.coe_lt_coe.mp hlr) ha
        set z := hazSize row.l r a
        have p := t0.mul ((t0.const_sub 1).mul_const z)
        rw [zero_mul] at p
        have q := ((shareBend_continuous.tendsto 0).comp p).mul (((t0.const_sub 1).mul_const z).pow 2)
        rw [shareBend_zero, sub_zero, one_mul] at q
        refine (q.const_mul row.n).congr' ?_
        filter_upwards [Ioo_mem_nhdsGT (show (0:ℝ) < 1 by norm_num)] with t ht
        have hu : 0 < (1 - t) * z := mul_pos (by linarith [ht.2]) hz
        have := ht.1.ne'
        have := hu.ne'
        have : 1 - t ≠ 0 := by linarith [ht.2]
        simp only [Function.comp]
        rw [shareBend_eq (mul_pos ht.1 hu)]
        field_simp
    · simp only [E₁]
      generalize row.goneBy = q at *
      induction q with
      | top => simp only [onEnd, mul_zero]; exact tendsto_const_nhds
      | coe q =>
        simp only [onEnd]
        have := (((t0.const_add 1).mul_const (hazSize row.aliveAt q a)).pow 2).const_mul row.n
        simpa using this
  rw [sumRows_neg] at lim
  set Z := -(sumRows rows fun row => Row.smoothBend row a 0) / 2 with hZ
  have Z0 : 0 < Z := by rw [hZ]; linarith
  obtain ⟨t, hZt, t0, t1⟩ := ((lim.eventually (lt_mem_nhds (show Z < _ by rw [hZ]; linarith))).and (Ioo_mem_nhdsGT (show (0:ℝ) < 1 by norm_num))).exists
  exact ⟨Z, t, Z0, t0, t1, hZt⟩

/-- The same for the rows of a Gompertz at any shape. -/
lemma zero_near_gomp (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (h0 : openFound rows = 0) (a : ℝ) : ∃ Z t, 0 < Z ∧ 0 < t ∧ t < 1 ∧
    Z < zeroBend rows t (fun row => onEnd (fun q => (1 + t) * spanOf row.aliveAt q a) row.goneBy) (fun row => onEnd (fun r => (1 - t) * spanOf row.l r a) row.r) := by
  obtain ⟨Z, t, Z0, t0, t1, hZt⟩ := zero_near (all_legal h a) (apart_same hD a) (by rw [openFounds_same]; exact h0) one_pos
  refine ⟨Z, t, Z0, t0, t1, hZt.trans_le (le_of_eq ?_)⟩
  have e₁ : (sumRows (rows.map (stretched a)) fun row => onEnd (fun _ => row.n * chiOf (t * onEnd (fun r => (1 - t) * hazSize row.l r 1) row.r)) row.r) =
      sumRows rows fun row => onEnd (fun _ => row.n * chiOf (t * onEnd (fun r => (1 - t) * spanOf row.l r a) row.r)) row.r :=
    sum_same _ _ a fun row => by
      obtain ⟨-, -, -, e4, e5, e6⟩ := stretched_parts a row
      rw [e4, e5, e6, onEnd_age, onEnd_age]; simp only [span_haz]
  have e₂ : (sumRows (rows.map (stretched a)) fun row => onEnd (fun _ => row.n * onEnd (fun q => (1 + t) * hazSize row.aliveAt q 1) row.goneBy ^ 2) row.goneBy) =
      sumRows rows fun row => onEnd (fun _ => row.n * onEnd (fun q => (1 + t) * spanOf row.aliveAt q a) row.goneBy ^ 2) row.goneBy :=
    sum_same _ _ a fun row => by
      obtain ⟨-, e2, e3, -, -, e6⟩ := stretched_parts a row
      rw [e2, e3, e6, onEnd_age, onEnd_age]; simp only [span_haz]
  unfold zeroBend; rw [e₁, e₂]

/-- **Short pieces about a shape with a best rate of 0** have a ceiling of the second kind that is next to `B^∞`. -/
lemma gZero_tends (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a B : ℝ} (h0 : openFound rows = 0) (hle : inRate (gTwo rows) (a, 0) ≤ 0) {η : ℝ} (hη : 0 < η) :
    ∃ δ > 0, ∀ x y, x < y → a - δ < x → y < a + δ → ∃ V, GZeroBound rows (B : EReal) x y V ∧ V ≤ B + η := by
  obtain ⟨Z, t, Z0, t0, t1, hZt⟩ := zero_near_gomp h hD h0 a
  set E₁ : Row → ℝ := fun row => onEnd (fun q => (1 + t) * spanOf row.aliveAt q a) row.goneBy with hE₁
  set E₂ : Row → ℝ := fun row => onEnd (fun r => (1 - t) * spanOf row.l r a) row.r with hE₂
  set g := min (t * Z) (min 1 (Z * η)) with hg
  have g0 : 0 < g := lt_min (mul_pos t0 Z0) (lt_min one_pos (mul_pos Z0 hη))
  have g1 : g ≤ t * Z := min_le_left _ _
  have g2 : g ≤ 1 := (min_le_right _ _).trans (min_le_left _ _)
  have g3 : g ≤ Z * η := (min_le_right _ _).trans (min_le_right _ _)
  have gain : g ^ 2 / (2 * zeroBend rows t E₁ E₂) ≤ η := by
    rw [div_le_iff₀ (by linarith)]
    have : g ^ 2 ≤ g := by nlinarith
    have : Z * η ≤ η * zeroBend rows t E₁ E₂ := by rw [mul_comm]; exact mul_le_mul_of_nonneg_left hZt.le hη.le
    nlinarith
  have cr : ContinuousAt (fun b => inRate (gTwo rows) (b, 0)) a :=
    ContinuousAt.comp (f := fun b : ℝ => (b, (0:ℝ))) (x := a) ((inRate_smooth (isOpen_gDomain rows) (two_steps h)).continuousOn.continuousAt ((isOpen_gDomain rows).mem_nhds (Or.inl h0))) (by fun_prop)
  have e₁ : ∀ᶠ b in 𝓝 a, inRate (gTwo rows) (b, 0) < g := cr.eventually (gt_mem_nhds (hle.trans_lt g0))
  have e₅ : ∀ᶠ b in 𝓝 a, ∀ row ∈ rows, (∀ q : ℝ, row.goneBy = q → spanOf row.aliveAt q b ≤ E₁ row) ∧ ∀ r : ℝ, row.r = r → 0 < E₂ row ∧ E₂ row ≤ spanOf row.l r b := by
    refine rows_near fun row hr => ?_
    obtain ⟨-, p2, p3⟩ := row_ends (h row hr)
    refine Filter.Eventually.and ?_ ?_
    · simp only [E₁]
      generalize row.goneBy = q at *
      induction q with
      | top => exact Eventually.of_forall fun b q hq => absurd hq.symm (WithTop.coe_ne_top)
      | coe q =>
        have hz := span_pos (p2 q rfl) a
        have := (span_near row.aliveAt q a).eventually (gt_mem_nhds (show spanOf row.aliveAt q a < (1 + t) * spanOf row.aliveAt q a by nlinarith))
        filter_upwards [this] with b hb q' hq
        obtain rfl := WithTop.coe_injective hq
        exact hb.le
    · simp only [E₂]
      generalize row.r = r at *
      induction r with
      | top => exact Eventually.of_forall fun b q hq => absurd hq.symm (WithTop.coe_ne_top)
      | coe r =>
        have hz := span_pos (p3 r rfl) a
        have := (span_near row.l r a).eventually (lt_mem_nhds (show (1 - t) * spanOf row.l r a < spanOf row.l r a by nlinarith))
        filter_upwards [this] with b hb r' hr'
        obtain rfl := WithTop.coe_injective hr'
        exact ⟨mul_pos (by linarith) hz, hb.le⟩
  obtain ⟨δ, hδ, near⟩ := Metric.eventually_nhds_iff.mp (e₁.and e₅)
  refine ⟨δ, hδ, fun x y hxy h₁ h₂ => ?_⟩
  have N := fun b (hb : b ∈ Icc x y) => near (y := b) (by rw [Real.dist_eq, abs_lt]; constructor <;> linarith [hb.1, hb.2])
  exact ⟨_, ⟨h0, B, g, rfl, fun b hb => (N b hb).1.le, Or.inr ⟨t, E₁, E₂, t0, fun b hb row hr => ((N b hb).2 row hr).1, fun b hb row hr => ((N b hb).2 row hr).2, g0, g1.trans (mul_le_mul_of_nonneg_left hZt.le t0.le), rfl⟩⟩, by linarith⟩

/-! ## They serve Theorem 1 -/

/-- At each shape there is a best rate above 0, or the rate 0 is best and the likelihood does not rise from there. -/
lemma gBest_or_zero (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (b : ℝ) : (∃ k, 0 < k ∧ inRate (gTwo rows) (b, k) = 0 ∧ gHighest rows b = gLik rows b k) ∨ (openFound rows = 0 ∧ inRate (gTwo rows) (b, 0) ≤ 0) := by
  obtain ⟨lo, hi, hdom, hlo, hb⟩ := rate_between_line h hD b b
  obtain ⟨t, ht, -, l⟩ := hb b (left_mem_Icc.mpr le_rfl)
  have hz : (b, t) ∈ gDomain rows := hdom ⟨left_mem_Icc.mpr le_rfl, ht⟩
  rcases (hlo.trans ht.1).eq_or_lt with h0 | h0
  · subst h0
    refine Or.inr ⟨hz.resolve_right (lt_irrefl _), ?_⟩
    refine le_of_tendsto (gTwo_deriv h hz).1.tendsto_slope_zero_right ?_
    filter_upwards [self_mem_nhdsWithin] with k hk
    have hk : 0 < k := hk
    have := l.1 ⟨k, hk, rfl⟩
    rw [← gTwo_eq h b hk] at this
    rw [zero_add, smul_eq_mul]
    exact mul_nonpos_of_nonneg_of_nonpos (inv_pos.mpr hk).le (sub_nonpos.mpr this)
  · refine Or.inl ⟨t, h0, ?_, ?_⟩
    · have hmax : IsLocalMax (fun k => gTwo rows (b, k)) t := by
        filter_upwards [Ioi_mem_nhds h0] with x hx
        rw [gTwo_eq h b hx]; exact l.1 ⟨x, hx, rfl⟩
      exact hmax.hasDerivAt_eq_zero (gTwo_deriv h hz).1
    · rw [← gTwo_eq h b h0]; exact l.sSup_eq

/-- **The ceilings of the package serve Theorem 1** of solved_gompertz.rst: no value on a piece is above its ceiling, and as pieces shrink to a shape the ceilings tend to no more than the larger of `ℓ*` there and `B^∞`. `best` is `B^∞`: no limit of the likelihood at a rate of 0 is above it (`gomp_limit_not_above`). `top` is any number
not below `L`, in the place of infinity. -/
theorem gPieceCeiling_serves (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {best : EReal} (hbest : ∀ b, (b, 0) ∈ gDomain rows → (gTwo rows (b, 0) : EReal) ≤ best) {top : ℝ} (htop : ∀ b, gHighest rows b ≤ top) :
    GPieces rows (fun x y => asReal top (gPieceCeiling rows best x y)) best where
  above := fun x y b hxb hby => asReal_ge (gPieceCeiling_above h hD hbest ⟨hxb, hby⟩) (htop b)
  tends := fun b M hM hbM η hη => by
    have fin : ∀ {x y V : ℝ}, (GLineBound rows x y V ∨ GZeroBound rows best x y V) → V ≤ M + η → x ≤ y → asReal top (gPieceCeiling rows best x y) ≤ M + η := fun {x y V} hV hVM hxy => by
      have le : gPieceCeiling rows best x y ≤ (V : EReal) := sInf_le ⟨V, hV, rfl⟩
      have nt : gPieceCeiling rows best x y ≠ ⊤ := ne_top_of_le_ne_top (EReal.coe_ne_top V) le
      have nb : gPieceCeiling rows best x y ≠ ⊥ := fun c => by
        have := gPieceCeiling_above h hD hbest (x := x) (y := y) (b := x) ⟨le_rfl, hxy⟩
        rw [c] at this; exact EReal.coe_ne_bot _ (le_bot_iff.mp this)
      unfold asReal
      rw [ite_eq_right nt]
      refine le_trans ?_ hVM
      rwa [← EReal.coe_le_coe_iff, EReal.coe_toReal nt nb]
    rcases gBest_or_zero h hD b with ⟨k, hk, h0, hv⟩ | ⟨h0, hle⟩
    · obtain ⟨δ, hδ, hall⟩ := gLine_tends h hD hk h0 hv hη
      refine ⟨δ, hδ, fun x y hxy h₁ h₂ => ?_⟩
      obtain ⟨V, hV, hVa⟩ := hall x y hxy h₁ h₂
      exact fin (Or.inl hV) (by linarith) hxy.le
    · have nb : best ≠ ⊥ := fun c => EReal.coe_ne_bot _ (le_bot_iff.mp (c ▸ hbest b (Or.inl h0)))
      have nt : best ≠ ⊤ := ne_top_of_le_ne_top (EReal.coe_ne_top M) hbM
      obtain ⟨B, rfl⟩ : ∃ B : ℝ, best = B := ⟨_, (EReal.coe_toReal nt nb).symm⟩
      have := EReal.coe_le_coe_iff.mp hbM
      obtain ⟨δ, hδ, hall⟩ := gZero_tends h hD (B := B) h0 hle hη
      refine ⟨δ, hδ, fun x y hxy h₁ h₂ => ?_⟩
      obtain ⟨V, hV, hVa⟩ := hall x y hxy h₁ h₂
      exact fin (Or.inr hV) (by linarith) hxy.le

end Surpyval.SolvedGompertzPackage

#print axioms Surpyval.SolvedGompertzPackage.gPieceCeiling_above
#print axioms Surpyval.SolvedGompertzPackage.gPieceCeiling_serves
