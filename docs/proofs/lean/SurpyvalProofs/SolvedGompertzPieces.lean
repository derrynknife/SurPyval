import SurpyvalProofs.SolvedGompertzRate
import SurpyvalProofs.SolvedManyPeaksPieces

/-!
# The ceilings of the pieces that the package works out, for a Gompertz

`docs/proofs/solved_gompertz.rst`, Lemma 1 (d) and the last sentence of the proof of Theorem 1: the ceilings of Theorem 10a of the counting page with Lemma 4 of the first page, along a line in the log of the rate
(`GLineBound`), or that of its Lemma 3 where it is lower (`GZeroBound`), serve Theorem 1 as well (`gPieceCeiling_serves`). `gPieceCeiling rows best x y` is the least number that these show for the piece from `x` to `y`,
and infinite where they show none; see `SolvedManyPeaksPieces.lean` for `asReal`. A piece may have 0 on it here. The package takes 0 for an end of two pieces.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzPieces

open SolvedGompertzCurve SolvedGompertzRight SolvedGompertzRate SolvedManyPeaksCeiling SolvedManyPeaksBest SolvedManyPeaksBend SolvedManyPeaksRate SolvedManyPeaksFar SolvedManyPeaksZero SolvedManyPeaksRows
open SolvedManyPeaksPieces (chi_continuous rows_near shareBend_zero asReal asReal_ge)

variable {rows : List Row}

/-- The slope in the log of the rate, over the rows. -/
noncomputable def gRateSum (rows : List Row) (b k : ℝ) : ℝ := sumRows rows fun row => row.gRate b k
/-- The slope along the line on which the log of the rate moves at the rate `φ`. -/
noncomputable def gLineSum (rows : List Row) (φ b k : ℝ) : ℝ := sumRows rows fun row => row.gAlong φ b k
/-- Minus the second derivative in the log of the rate where the first is 0. -/
noncomputable def gBendSum (rows : List Row) (b k : ℝ) : ℝ := sumRows rows fun row => row.gBendsInRate b k

lemma gTwice_smooth (h : ∀ row ∈ rows, row.Legal) : ContDiffOn ℝ ((1:ℕ) + 1) (gTwo rows) (gDomain rows) := by simpa [one_add_one_eq_two] using gTwo_smooth h

/-- With (D) the likelihood bends down in the rate, at every rate above 0. -/
lemma gBendSum_pos (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (b : ℝ) {k : ℝ} (hk : 0 < k) : 0 < gBendSum rows b k := by
  have share : ∀ (F : Row → ℝ) (c : ℝ), (sumRows rows fun row => F row / c) = sumRows rows F / c := fun F c => by
    unfold sumRows; simp only [div_eq_mul_inv]; rw [List.sum_map_mul_right]
  have d₁ : HasDerivAt (fun x => gRateSum rows b (x * k) / x) (-gBendSum rows b k) 1 := by
    have t := hasDeriv_sumRows (F := fun row x => row.gRate b (x * k) / x) (F' := fun row x => -(row.gBendsInRate b (x * k) / x ^ 2)) (b := 1)
      fun row hr => (Row.hasDeriv_gRateIn (h row hr) hk one_pos).2
    rw [sumRows_neg, share] at t
    simp only [one_mul, one_pow, div_one] at t
    exact t.congr_of_eventuallyEq (Eventually.of_forall fun y => (share _ _).symm)
  have d₂ : HasDerivAt (fun x => gRateSum rows b (x * k) / x) (k * (inRate (inRate (gTwo rows)) (b, k) * k)) 1 := by
    have t := (gTwo_deriv h (mem_gDomain (rows := rows) (b := b) hk)).2
    have t' := (HasDerivAt.comp (1:ℝ) (h₂ := fun k => inRate (gTwo rows) (b, k)) (h := fun x : ℝ => x * k) (by simpa using t) ((hasDerivAt_id (1:ℝ)).mul_const k)).const_mul k
    simp only [one_mul] at t'
    refine t'.congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds one_pos] with x hx
    have := gRate_rows h b (mul_pos hx hk)
    simp only [Function.comp]
    rw [div_eq_iff hx.ne', show gRateSum rows b (x * k) = _ from this.symm]; ring
  have e := d₁.unique d₂
  have := gomp_bends_down h hD hk.le (mem_gDomain (b := b) hk)
  nlinarith [mul_pos hk hk]

lemma g_row_bend_eq {row : Row} (h : row.Legal) (hf : Row.Found row) (b k x : ℝ) : row.gBendsInRate b (x * k) =
    row.n * (onEnd (fun r => chiOf (x * k * ageSize row.l r b)) row.r + (if row.r = ⊤ then 1 else 0) - onEnd (fun q => chiOf (x * k * ageSize row.aliveAt q b)) row.goneBy) := by
  have e : ∀ (F : ℝ → ℝ) (q : WithTop ℝ), onEnd (fun q => 1 - F q) q = (if q = ⊤ then 0 else 1) - onEnd F q := by
    intro F q
    induction q with
    | top => simp [onEnd]
    | coe q => simp [onEnd]
  obtain ⟨-, -, -, -, -, hk⟩ := row.parts h
  rw [Row.gBendsInRate, e, e]
  rcases hk with ⟨h₁, h₂, -⟩ | ⟨h₁, h₂⟩
  · rw [h₁, h₂]
    by_cases hr : row.r = ⊤ <;> simp [hr, onEnd]
  · have hg : row.goneBy ≠ ⊤ := hf.resolve_left (by rw [h₁]; norm_num)
    rw [h₁]
    by_cases hr : row.r = ⊤ <;> simp [hr, hg, onEnd]

/-- At a shape there is a rate above 0 at which the slope in it is 0, or 0 is the best rate. -/
lemma g_best_or_zero (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (a : ℝ) :
    (∃ c₀, gRateSum rows a (exp c₀) = 0) ∨ ((a, 0) ∈ gDomain rows ∧ inRate (gTwo rows) (a, 0) ≤ 0) := by
  obtain ⟨lo, hi, hdom, hlo, hall⟩ := gomp_rate_between h hD (b₀ := a) (B := a)
  obtain ⟨t, ht, -, top, hh⟩ := hall a ⟨le_rfl, le_rfl⟩
  have hin : (a, t) ∈ gDomain rows := hdom ⟨⟨le_rfl, le_rfl⟩, ht⟩
  rcases (hlo.trans ht.1).eq_or_lt with e | e
  · subst e
    refine Or.inr ⟨hin, ?_⟩
    have d := (gTwo_deriv h hin).1.hasDerivWithinAt (s := Ioi 0)
    rw [hasDerivWithinAt_iff_tendsto_slope, sdiff_singleton_eq_self (by simp)] at d
    refine le_of_tendsto d ?_
    filter_upwards [self_mem_nhdsWithin] with k hk
    rw [slope_def_field]
    exact div_nonpos_of_nonpos_of_nonneg (by linarith [top k hk]) (by simpa using (mem_Ioi.mp hk).le)
  · refine Or.inl ⟨log t, ?_⟩
    rw [exp_log e, show gRateSum rows a t = _ from (gRate_rows h a e).symm]
    have : IsLocalMax (fun k => gTwo rows (a, k)) t := (lt_mem_nhds e).mono fun k hk => top k hk
    rw [this.hasDerivAt_eq_zero (gTwo_deriv h hin).1, zero_mul]

/-- The highest value at a shape is that at the rate whose slope is 0. -/
lemma gHighest_at (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a k : ℝ} (hk : 0 < k) (h0 : gRateSum rows a k = 0) : gHighest rows a = sumRows rows fun row => row.gValue a k := by
  rw [← gompLogLik_eq h a hk]
  refine le_antisymm (SolvedGompertzDown.gHighest_le fun k' hk' => ?_) (gLik_le_highest h hD hk)
  rw [gompLogLik_eq h a hk, gompLogLik_eq h a hk']
  have d := hasDeriv_sumRows (F := fun row x => row.gValue a (x * k)) (F' := fun row x => row.gRate a (x * k) / x) (b := 1) fun row hr => (Row.hasDeriv_gRateIn (h row hr) hk one_pos).1
  simp only [one_mul, div_one] at d
  rw [show (sumRows rows fun row => row.gRate a k) = 0 from h0] at d
  have := tangent_above (gomp_conc h a hk) one_pos (div_pos hk' hk) d
  simpa [hk.ne'] using this

section Near

variable (h : ∀ row ∈ rows, row.Legal) (a : ℝ) {k : ℝ}
include h

omit h in
lemma held (k b : ℝ) : HasDerivAt (fun _ : ℝ => k) (k * 0) b := (hasDerivAt_const b k).congr_deriv (by simp)

lemma gRate_near (hk : 0 < k) : ContinuousAt (fun b => gRateSum rows b k) a :=
  (hasDeriv_sumRows (F := fun row b => row.gRate b k) (F' := fun row b => row.gRateMoves 0 b k) fun row hr => Row.hasDeriv_gRate (h row hr) (held k a) hk).continuousAt

lemma gLine_near (hk : 0 < k) : ContinuousAt (fun b => gLineSum rows 0 b k) a :=
  (hasDeriv_sumRows (F := fun row b => row.gAlong 0 b k) (F' := fun row b => row.gBends 0 b k) fun row hr => Row.hasDeriv_gAlong (h row hr) (held k a) hk).continuousAt

lemma gValue_near (hk : 0 < k) : ContinuousAt (fun b => sumRows rows fun row => row.gValue b k) a :=
  (hasDeriv_sumRows (F := fun row b => row.gValue b k) (F' := fun row b => row.gAlong 0 b k) fun row hr => Row.hasDeriv_gValue (h row hr) (held k a) hk).continuousAt

lemma gBends_near (hk : 0 < k) : ContinuousAt (fun b => sumRows rows fun row => row.gBends 0 b k) a := by
  refine tendsto_sumRows (F := fun row b => row.gBends 0 b k) fun row hr => ?_
  obtain ⟨-, -, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
  have size : ∀ {p q : ℝ}, p < q → ContinuousAt (fun b => k * ageSize p q b) a := fun hpq => (hasDeriv_ageSize hpq a).continuousAt.const_mul k
  have mean : ∀ {p q : ℝ}, p < q → ContinuousAt (fun b => 0 + ageTilt p q b) a := fun hpq => ((hasDeriv_ageTilt hpq a).continuousAt.const_add 0)
  have eta : ∀ {p q : ℝ}, p < q → ContinuousAt (fun b => etaOf (k * ageSize p q b)) a := fun {p q} hpq =>
    ContinuousAt.comp (f := fun b => k * ageSize p q b) (x := a) (hasDeriv_etaOf (mul_pos hk (ageSize_pos hpq a))).continuousAt (size hpq)
  have part : ∀ {p q : ℝ}, p < q → ContinuousAt (fun b => bendPart (k * ageSize p q b) (0 + ageTilt p q b) (ageSpread p q b)) a := fun {p q} hpq => by
    unfold bendPart
    exact ((eta hpq).mul (ageSpread_continuous hpq a)).add (((eta hpq).mul ((continuousAt_const.sub (size hpq)).sub (eta hpq))).mul ((mean hpq).pow 2))
  have c₁ : ContinuousAt (fun b => -(k * ageSize row.l row.aliveAt b * ((0 + ageTilt row.l row.aliveAt b) ^ 2 + ageSpread row.l row.aliveAt b))) a := by
    rcases hls.eq_or_lt with e | lt
    · have : (fun b => -(k * ageSize row.l row.aliveAt b * ((0 + ageTilt row.l row.aliveAt b) ^ 2 + ageSpread row.l row.aliveAt b))) = fun _ => 0 := by
        funext b; rw [e, ageSize_self]; simp
      rw [this]; exact continuousAt_const
    · exact ((size lt).mul (((mean lt).pow 2).add (ageSpread_continuous lt a))).neg
  have c₂ : ContinuousAt (fun b => onEnd (fun q => bendPart (k * ageSize row.aliveAt q b) (0 + ageTilt row.aliveAt q b) (ageSpread row.aliveAt q b)) row.goneBy) a := by
    generalize row.goneBy = q at *
    induction q with
    | top => exact continuousAt_const
    | coe q => exact part (WithTop.coe_lt_coe.mp hstop)
  have c₃ : ContinuousAt (fun b => onEnd (fun r => bendPart (k * ageSize row.l r b) (0 + ageTilt row.l r b) (ageSpread row.l r b)) row.r) a := by
    generalize row.r = r at *
    induction r with
    | top => exact continuousAt_const
    | coe r => exact part (WithTop.coe_lt_coe.mp hlr)
  exact (((c₁.add c₂).sub c₃).const_mul row.n).tendsto

end Near

/-- The bend at a rate of 0, where no unit is known to have failed in a window without an end. -/
lemma g_bend_zero (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (h0 : SolvedManyPeaksRows.openFound rows = 0) (a : ℝ) :
    0 < sumRows rows fun row => row.n * (1 / 12 * onEnd (fun r => ageSize row.l r a ^ 2) row.r) - 1 / 12 * (row.n * onEnd (fun q => ageSize row.aliveAt q a ^ 2) row.goneBy) := by
  have hL := flat_rows_legal h a
  have h0' : SolvedManyPeaksRows.openFound (rows.map (flat a)) = 0 := (flat_rows_open h a).trans h0
  have first : ∀ k, inRate (gTwo rows) (a, k) = sumRows (rows.map (flat a)) fun row => Row.smoothSlope row 1 k := fun k => by
    rw [flat_inRate h (Or.inl h0)]
    refine (inTwo_deriv hL ⟨one_pos, Or.inl h0'⟩).1.unique ?_
    have : (fun k => inTwo (rows.map (flat a)) (1, k)) = fun k => sumRows (rows.map (flat a)) fun row => Row.smoothPart row (1, k) := by
      funext k; simp [inTwo, h0', smoothPart]
    rw [this]
    exact sum_hasDeriv (F := fun row k => Row.smoothPart row (1, k)) _ fun row => hasDeriv_smooth row 1 k
  have second : inRate (inRate (gTwo rows)) (a, 0) = sumRows (rows.map (flat a)) fun row => Row.smoothBend row 1 0 := by
    refine (gTwo_deriv h (Or.inl h0)).2.unique ?_
    simp only [first]
    exact sum_hasDeriv (F := fun row k => Row.smoothSlope row 1 k) _ fun row => hasDeriv_smoothSlope row 1 0
  have neg := gomp_bends_down h hD le_rfl (show (a, 0) ∈ gDomain rows from Or.inl h0)
  rw [second] at neg
  have e : (sumRows (rows.map (flat a)) fun row => Row.smoothBend row 1 0) =
      -sumRows rows fun row => row.n * (1 / 12 * onEnd (fun r => ageSize row.l r a ^ 2) row.r) - 1 / 12 * (row.n * onEnd (fun q => ageSize row.aliveAt q a ^ 2) row.goneBy) := by
    rw [← sumRows_neg]
    unfold sumRows
    rw [List.map_map]
    refine congrArg List.sum (List.map_congr_left fun row hr => ?_)
    obtain ⟨-, -, hla, hag, -, -⟩ := row.parts (h row hr)
    obtain ⟨e₁, -, e₃, e₄, e₅, e₆⟩ := flat_parts (h row hr) a
    have m : ∀ (F : ℝ → ℝ) (q : WithTop ℝ), onEnd (fun q => F q * (1 / 12)) q = 1 / 12 * onEnd F q := fun F q => by
      induction q with
      | top => simp [onEnd]
      | coe q => simp only [gEnd_coe]; ring
    simp only [Function.comp]
    unfold Row.smoothBend
    simp only [zero_mul, shareBend_zero, e₁, e₃, e₄, e₅, e₆, onEnd_map, hazSize_one, sub_zero]
    have k₁ : onEnd (fun q => (ageSize row.l q a - ageSize row.l row.aliveAt a) ^ 2 * (1 / 12)) row.goneBy = onEnd (fun q => ageSize row.aliveAt q a ^ 2 * (1 / 12)) row.goneBy :=
      onEnd_same fun q hq => by rw [ageSize_add hla (WithTop.coe_lt_coe.mp (hq ▸ hag)).le, add_sub_cancel_left]
    rw [k₁, m, m]; ring
  rw [e] at neg; linarith

/-! ## The bounds -/

open Classical in
/-- Theorem 10a of the counting page with Lemma 4: `V` is the value at `m` on the line `c + φ (b - m)` of the log of the rate, what the likelihood rises by at most along the line on either side
(`sideRise`, by the slope at `m`, between `-Am` and `Ap`, and `M`, at least the second slope along the line all over the piece), and what a better rate adds at most, `s ^ 2 / (2 μ)`:
`s` is at least the slope in the log of the rate in size, all over the piece, `μ` at most the sum of Lemma 4 (a), and `s ≤ f μ`. -/
def GLineBound (rows : List Row) (x y V : ℝ) : Prop :=
  ∃ (m c φ Ap Am M s f μ : ℝ) (most least : Row → ℝ), m ∈ Icc x y ∧ 0 ≤ Ap ∧ 0 ≤ Am ∧ gLineSum rows φ m (exp c) ≤ Ap ∧ -Am ≤ gLineSum rows φ m (exp c) ∧
    (∀ b ∈ Icc x y, (sumRows rows fun row => row.gBends φ b (lineK c φ m b)) ≤ M) ∧ (∀ b ∈ Icc x y, |gRateSum rows b (lineK c φ m b)| ≤ s) ∧
    (∀ b ∈ Icc x y, ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → lineK c φ m b * ageSize row.aliveAt q b ≤ most row) ∧
    (∀ b ∈ Icc x y, ∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < least row ∧ least row ≤ lineK c φ m b * ageSize row.l r b) ∧ 0 < μ ∧
    μ ≤ (sumRows rows fun row => if row.exact = 1 ∨ row.goneBy ≠ ⊤ then Row.leastBend row f (most row) (least row) else 0) ∧ s ≤ f * μ ∧
    V = (sumRows rows fun row => row.gValue m (exp c)) + max (sideRise Ap M (y - m)) (sideRise Am M (m - x)) + s ^ 2 / (2 * μ)

/-- Lemma 3: no unit is known to have failed in a window without an end, `g` is at least the slope in the rate at the rate 0 all over the piece, and `V` is the best limit `B`, or that and
`g ^ 2 / (2 μ)`. -/
def GZeroBound (rows : List Row) (best : EReal) (x y V : ℝ) : Prop :=
  SolvedManyPeaksRows.openFound rows = 0 ∧ ∃ B g : ℝ, best = B ∧ (∀ b ∈ Icc x y, inRate (gTwo rows) (b, 0) ≤ g) ∧
    ((g ≤ 0 ∧ V = B) ∨ ∃ (K : ℝ) (E₁ E₂ : Row → ℝ), 0 < K ∧ (∀ b ∈ Icc x y, ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → ageSize row.aliveAt q b ≤ E₁ row) ∧
      (∀ b ∈ Icc x y, ∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < E₂ row ∧ E₂ row ≤ ageSize row.l r b) ∧ 0 < g ∧ g ≤ K * zeroBend rows K E₁ E₂ ∧ V = B + g ^ 2 / (2 * zeroBend rows K E₁ E₂))

/-- The ceiling of a piece: the least of these. -/
noncomputable def gPieceCeiling (rows : List Row) (best : EReal) (x y : ℝ) : EReal := sInf {V | ∃ V' : ℝ, (GLineBound rows x y V' ∨ GZeroBound rows best x y V') ∧ V = V'}

lemma g_line_above (h : ∀ row ∈ rows, row.Legal) {x y V b : ℝ} (hV : GLineBound rows x y V) (hb : b ∈ Icc x y) : gHighest rows b ≤ V := by
  classical
  obtain ⟨m, c, φ, Ap, Am, M, s, f, μ, most, least, hm, hAp0, hAm0, hAp, hAm, hM, hs, hmost, hleast, hμ, hμ', hsf, rfl⟩ := hV
  have em : lineK c φ m m = exp c := by simp [lineK]
  have h1 := below_parabola (G := fun b => sumRows rows fun row => row.gValue b (lineK c φ m b)) (G' := fun b => sumRows rows fun row => row.gAlong φ b (lineK c φ m b))
    (G'' := fun b => sumRows rows fun row => row.gBends φ b (lineK c φ m b)) (convex_Icc x y) hm hb
    (fun x hx => hasDeriv_sumRows (F := fun row b => row.gValue b (lineK c φ m b)) (F' := fun row b => row.gAlong φ b (lineK c φ m b)) fun row hr =>
      Row.hasDeriv_gValue (h row hr) (hasDeriv_lineK c φ m x) (lineK_pos _ _ _ _))
    (fun x hx => hasDeriv_sumRows (F := fun row b => row.gAlong φ b (lineK c φ m b)) (F' := fun row b => row.gBends φ b (lineK c φ m b)) fun row hr =>
      Row.hasDeriv_gAlong (h row hr) (hasDeriv_lineK c φ m x) (lineK_pos _ _ _ _)) hM
  simp only [em] at h1
  have line : (sumRows rows fun row => row.gValue b (lineK c φ m b)) ≤ (sumRows rows fun row => row.gValue m (exp c)) + max (sideRise Ap M (y - m)) (sideRise Am M (m - x)) := by
    rcases le_total m b with hmb | hbm
    · have h2 := (side_ceiling (M := M) hAp0 hAp (sub_nonneg.mpr hmb) (sub_le_sub_right hb.2 m)).1
      have := le_max_left (sideRise Ap M (y - m)) (sideRise Am M (m - x))
      unfold gLineSum at h2; linarith
    · have h2 := (side_ceiling (M := M) (s := -gLineSum rows φ m (exp c)) hAm0 (by linarith) (sub_nonneg.mpr hbm) (sub_le_sub_left hb.1 m)).1
      have e : (m - b) ^ 2 = (b - m) ^ 2 := by ring
      rw [e] at h2
      have := le_max_right (sideRise Ap M (y - m)) (sideRise Am M (m - x))
      unfold gLineSum at h2; linarith
  refine SolvedGompertzDown.gHighest_le fun k' hk' => ?_
  have hk := lineK_pos c φ m b
  have h3 := gomp_better_rate_adds h b hk most least (hmost b hb) (hleast b hb) hμ hμ' (hs b hb) hsf (x := k' / lineK c φ m b) (div_pos hk' hk)
  rw [div_mul_cancel₀ _ hk.ne', ← gompLogLik_eq h b hk'] at h3
  linarith

lemma g_zero_above (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {best : EReal} (hbest : ∀ b, (b, 0) ∈ gDomain rows → (gTwo rows (b, 0) : EReal) ≤ best) {x y V b : ℝ} (hV : GZeroBound rows best x y V)
    (hb : b ∈ Icc x y) : gHighest rows b ≤ V := by
  obtain ⟨h0, B, g, rfl, hg, hh⟩ := hV
  have le := EReal.coe_le_coe_iff.mp (hbest b (Or.inl h0))
  obtain ⟨z₁, z₂⟩ := gomp_rate_zero_ceiling h hD h0 b (hg b hb)
  rcases hh with ⟨hg0, rfl⟩ | ⟨K, E₁, E₂, hK, h₁, h₂, hg0, hgK, rfl⟩
  · exact (z₁ hg0).trans le
  · have := z₂ hK (h₁ b hb) (h₂ b hb) hg0 hgK; linarith

/-- No value on a piece is above its ceiling. -/
theorem gPieceCeiling_above (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {best : EReal} (hbest : ∀ b, (b, 0) ∈ gDomain rows → (gTwo rows (b, 0) : EReal) ≤ best) {x y b : ℝ} (hb : b ∈ Icc x y) :
    (gHighest rows b : EReal) ≤ gPieceCeiling rows best x y := by
  refine le_sInf ?_
  rintro _ ⟨V, hV | hV, rfl⟩
  · exact EReal.coe_le_coe_iff.mpr (g_line_above h hV hb)
  · exact EReal.coe_le_coe_iff.mpr (g_zero_above h hD hbest hV hb)

/-! ## Short pieces, where the best rate is above 0 -/

open Classical in
/-- The sum of Lemma 4 (a) for a small `f = t`, with hazards that are off by the share `t`, is more than half the bend at the shape and the best rate. -/
lemma g_least_near (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (a : ℝ) {k : ℝ} (hk : 0 < k) : ∃ t, 0 < t ∧ t < 1 / 2 ∧
    gBendSum rows a k / 2 < sumRows rows fun row => if row.exact = 1 ∨ row.goneBy ≠ ⊤ then
      Row.leastBend row t (onEnd (fun q => (1 + t) * (k * ageSize row.aliveAt q a)) row.goneBy) (onEnd (fun r => (1 - t) * (k * ageSize row.l r a)) row.r) else 0 := by
  have hB := gBendSum_pos h hD a hk
  -- each row's number is at least one that is continuous
  let G : Row → ℝ → ℝ := fun row t => if row.exact = 1 ∨ row.goneBy ≠ ⊤ then
    row.n * ((if row.r = ⊤ then 1 else onEnd (fun r => chiOf ((1 + t) * ((1 - t) * (k * ageSize row.l r a)))) row.r) / (1 + t) ^ 2 -
      onEnd (fun q => chiOf ((1 - t) * ((1 + t) * (k * ageSize row.aliveAt q a))) / (1 - t) ^ 2) row.goneBy) else 0
  have lim : ∀ row ∈ rows, Tendsto (G row) (𝓝[>] 0) (𝓝 (row.gBendsInRate a k)) := fun row hr => by
    obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts (h row hr)
    by_cases hf : row.exact = 1 ∨ row.goneBy ≠ ⊤
    · have e := g_row_bend_eq (h row hr) hf a k 1
      simp only [one_mul] at e
      rw [e]
      have t0 : Tendsto (fun t : ℝ => t) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
      have up : ∀ {z : ℝ}, 0 < z → Tendsto (fun t : ℝ => chiOf ((1 + t) * ((1 - t) * z))) (𝓝[>] 0) (𝓝 (chiOf z)) := fun {z} hz => by
        have p := ((t0.const_add 1).mul (((t0.const_sub 1)).mul_const z))
        rw [add_zero, sub_zero, one_mul, one_mul] at p
        exact (chi_continuous hz).tendsto.comp p
      have dn : ∀ {z : ℝ}, 0 < z → Tendsto (fun t : ℝ => chiOf ((1 - t) * ((1 + t) * z)) / (1 - t) ^ 2) (𝓝[>] 0) (𝓝 (chiOf z)) := fun {z} hz => by
        have p := ((t0.const_sub 1).mul (((t0.const_add 1)).mul_const z))
        rw [add_zero, sub_zero, one_mul, one_mul] at p
        have := ((chi_continuous hz).tendsto.comp p).div ((t0.const_sub 1).pow 2) (by norm_num)
        rw [sub_zero, one_pow, div_one] at this; exact this
      have one : Tendsto (fun t : ℝ => (1 + t) ^ 2) (𝓝[>] 0) (𝓝 1) := by simpa using (t0.const_add 1).pow 2
      simp only [G, ite_eq_left hf]
      refine Tendsto.const_mul _ (Tendsto.sub ?_ ?_)
      · generalize row.r = r at *
        induction r with
        | top => simp only [ite_true, gEnd_top, zero_add]; simpa [Pi.div_def] using (tendsto_const_nhds (x := (1:ℝ))).div one one_ne_zero
        | coe r =>
          have hz := mul_pos hk (ageSize_pos (WithTop.coe_lt_coe.mp hlr) a)
          simp only [WithTop.coe_ne_top, ite_false, gEnd_coe, add_zero]
          simpa [Pi.div_def] using (up hz).div one one_ne_zero
      · generalize row.goneBy = q at *
        induction q with
        | top => simp only [gEnd_top]; exact tendsto_const_nhds
        | coe q =>
          simp only [gEnd_coe]
          exact dn (mul_pos hk (ageSize_pos (WithTop.coe_lt_coe.mp hstop) a))
    · simp only [G, ite_eq_right hf]
      push Not at hf
      have hg : row.exact = 0 := by rcases hkind with ⟨h₁, -⟩ | ⟨h₁, -⟩ <;> [exact absurd h₁ hf.1; exact h₁]
      have hr' : row.r = ⊤ := by
        rcases hkind with ⟨h₁, -⟩ | ⟨-, h₂⟩
        · exact absurd h₁ hf.1
        · rw [hf.2] at h₂; exact top_le_iff.mp h₂
      have : row.gBendsInRate a k = 0 := by unfold Row.gBendsInRate; rw [hg, hf.2, hr']; simp [onEnd]
      rw [this]; exact tendsto_const_nhds
  have tot := tendsto_sumRows (F := G) lim
  obtain ⟨t, ht, ht1⟩ := ((tot.eventually (lt_mem_nhds (show gBendSum rows a k / 2 < sumRows rows fun row => row.gBendsInRate a k from half_lt_self hB))).and
    (Ioo_mem_nhdsGT (show (0:ℝ) < 1 / 2 by norm_num))).exists
  refine ⟨t, ht1.1, ht1.2, ht.trans_le (sumRows_le fun row hr => ?_)⟩
  obtain ⟨hn, -, -, -, -, hkind⟩ := Row.parts (h row hr)
  by_cases hf : row.exact = 1 ∨ row.goneBy ≠ ⊤
  swap
  · simp only [G, ite_eq_right hf]; exact le_rfl
  simp only [G, ite_eq_left hf]
  unfold Row.leastBend
  refine mul_le_mul_of_nonneg_left (le_max_of_le_right (le_max_of_le_left (sub_le_sub (le_of_eq ?_) ?_))) hn.le
  · congr 1
    generalize row.r = r
    induction r with
    | top => simp
    | coe r => simp [onEnd]
  · rcases hkind with ⟨h₁, h₂, -⟩ | ⟨h₁, -⟩
    · rw [h₁, h₂, ite_eq_left rfl, gEnd_top]
    · rw [h₁, ite_eq_right zero_ne_one]
      have hq := hf.resolve_left (by rw [h₁]; exact zero_ne_one)
      obtain ⟨q, hq⟩ := WithTop.ne_top_iff_exists.mp hq
      rw [← hq, gEnd_coe, gEnd_coe]
      unfold mostChi
      rw [ite_eq_left (by linarith [ht1.2])]
      exact min_le_left _ _

lemma ageSize_near {p q : ℝ} (hpq : p < q) (a : ℝ) : ContinuousAt (fun b => ageSize p q b) a := (hasDeriv_ageSize hpq a).continuousAt

/-- **Short pieces about a shape with a best rate above 0** have a ceiling of the first kind that is next to `ℓ*` there. -/
lemma g_line_tends (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a c₀ : ℝ} (h0 : gRateSum rows a (exp c₀) = 0) {η : ℝ} (hη : 0 < η) :
    ∃ δ > 0, ∀ x y, x < y → a - δ < x → y < a + δ → ∃ V, GLineBound rows x y V ∧ V ≤ gHighest rows a + η := by
  classical
  have hk := exp_pos c₀
  set k := exp c₀ with hkdef
  have hB := gBendSum_pos h hD a hk
  obtain ⟨t, t0, t1, hleast⟩ := g_least_near h hD a hk
  set μ := gBendSum rows a k / 2 with hμ
  have μ0 : 0 < μ := half_pos hB
  set most : Row → ℝ := fun row => onEnd (fun q => (1 + t) * (k * ageSize row.aliveAt q a)) row.goneBy
  set least : Row → ℝ := fun row => onEnd (fun r => (1 - t) * (k * ageSize row.l r a)) row.r
  -- the slope in the rate that is allowed
  set s := min (t * μ) (min 1 (μ * η / 2)) with hs
  have s0 : 0 < s := lt_min (mul_pos t0 μ0) (lt_min one_pos (by positivity))
  have s1 : s ≤ t * μ := min_le_left _ _
  have s2 : s ≤ 1 := (min_le_right _ _).trans (min_le_left _ _)
  have s3 : s ≤ μ * η / 2 := (min_le_right _ _).trans (min_le_right _ _)
  have gain : s ^ 2 / (2 * μ) ≤ η / 4 := by
    rw [div_le_iff₀ (by positivity)]
    have : s ^ 2 ≤ s := by nlinarith
    linarith
  set A := |gLineSum rows 0 a k| + 1
  set M := |sumRows rows fun row => row.gBends 0 a k| + 1
  have A0 : 0 < A := by positivity
  have M0 : 0 < M := by positivity
  have e₁ : ∀ᶠ b in 𝓝 a, |gRateSum rows b k| < s := by
    have := (gRate_near h a hk).abs
    exact this.eventually (gt_mem_nhds (by change |gRateSum rows a k| < s; rw [h0, abs_zero]; exact s0))
  have e₂ : ∀ᶠ b in 𝓝 a, |gLineSum rows 0 b k| < A := (gLine_near h a hk).abs.eventually (gt_mem_nhds (lt_add_one _))
  have e₃ : ∀ᶠ b in 𝓝 a, |sumRows rows fun row => row.gBends 0 b k| < M := (gBends_near h a hk).abs.eventually (gt_mem_nhds (lt_add_one _))
  have e₄ : ∀ᶠ b in 𝓝 a, (sumRows rows fun row => row.gValue b k) < gHighest rows a + η / 4 := by
    have hv : gHighest rows a = sumRows rows fun row => row.gValue a k := by
      exact gHighest_at h hD hk h0
    have c := gValue_near h a hk
    exact c.eventually (gt_mem_nhds (by rw [hv]; linarith))
  have e₅ : ∀ᶠ b in 𝓝 a, ∀ row ∈ rows, (∀ q : ℝ, row.goneBy = q → k * ageSize row.aliveAt q b ≤ most row) ∧ ∀ r : ℝ, row.r = r → 0 < least row ∧ least row ≤ k * ageSize row.l r b := by
    refine rows_near fun row hr => ?_
    obtain ⟨-, hl, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
    refine Filter.Eventually.and ?_ ?_
    · simp only [most]
      generalize row.goneBy = q at *
      induction q with
      | top => exact Eventually.of_forall fun b q hq => absurd hq.symm (WithTop.coe_ne_top)
      | coe q =>
        have hz := mul_pos hk (ageSize_pos (WithTop.coe_lt_coe.mp hstop) a)
        have := ((ageSize_near (WithTop.coe_lt_coe.mp hstop) a).const_mul k).eventually (gt_mem_nhds (show k * ageSize row.aliveAt q a < (1 + t) * (k * ageSize row.aliveAt q a) by nlinarith))
        filter_upwards [this] with b hb q' hq
        obtain rfl := WithTop.coe_injective hq
        exact hb.le
    · simp only [least]
      generalize row.r = r at *
      induction r with
      | top => exact Eventually.of_forall fun b q hq => absurd hq.symm (WithTop.coe_ne_top)
      | coe r =>
        have hz := mul_pos hk (ageSize_pos (WithTop.coe_lt_coe.mp hlr) a)
        have := ((ageSize_near (WithTop.coe_lt_coe.mp hlr) a).const_mul k).eventually (lt_mem_nhds (show (1 - t) * (k * ageSize row.l r a) < k * ageSize row.l r a by nlinarith))
        filter_upwards [this] with b hb r' hr'
        obtain rfl := WithTop.coe_injective hr'
        exact ⟨mul_pos (by linarith) hz, hb.le⟩
  obtain ⟨δ, hδ, near⟩ := Metric.eventually_nhds_iff.mp (e₁.and (e₂.and (e₃.and (e₄.and e₅))))
  refine ⟨min δ (min 1 (η / (4 * (A + M)))), lt_min hδ (lt_min one_pos (by positivity)), fun x y hxy h₁ h₂ => ?_⟩
  set d := min δ (min 1 (η / (4 * (A + M)))) with hd
  have d1 : d ≤ δ := min_le_left _ _
  have d2 : d ≤ 1 := (min_le_right _ _).trans (min_le_left _ _)
  have d3 : d * (4 * (A + M)) ≤ η := by rw [← le_div_iff₀ (by positivity)]; exact (min_le_right _ _).trans (min_le_right _ _)
  have line : ∀ m b, lineK c₀ 0 m b = k := fun m b => by simp [lineK, hkdef]
  have inn : ∀ b ∈ Icc x y, dist b a < δ := fun b hb => by rw [Real.dist_eq, abs_lt]; constructor <;> linarith [hb.1, hb.2]
  have mm : (x + y) / 2 ∈ Icc x y := ⟨by linarith, by linarith⟩
  have N := fun b (hb : b ∈ Icc x y) => near (inn b hb)
  have lm := abs_lt.mp (N _ mm).2.1
  refine ⟨_, ⟨(x + y) / 2, c₀, 0, A, A, M, s, t, μ, most, least, mm, A0.le, A0.le, lm.2.le, lm.1.le, fun b hb => ?_, fun b hb => ?_, fun b hb row hr => ?_, fun b hb row hr => ?_, μ0, ?_, s1, rfl⟩, ?_⟩
  · rw [line]; exact (le_abs_self _).trans (N b hb).2.2.1.le
  · rw [line]; exact (N b hb).1.le
  · rw [line]; exact ((N b hb).2.2.2.2 row hr).1
  · rw [line]; exact ((N b hb).2.2.2.2 row hr).2
  · refine hleast.le.trans (le_of_eq (sumRows_congr fun row _ => ?_))
    congr
  · have side : ∀ w, 0 ≤ w → w ≤ d → sideRise A M w ≤ η / 4 := fun w hw hwd => by
      unfold sideRise
      rw [ite_eq_right (fun hc => absurd hc.1 (not_lt.mpr M0.le))]
      have : w * (A + M * w / 2) ≤ d * (A + M) := mul_le_mul hwd (by nlinarith) (by positivity) (hw.trans hwd)
      linarith
    have v := (N _ mm).2.2.2.1
    have := max_le (side (y - (x + y) / 2) (by linarith) (by linarith)) (side ((x + y) / 2 - x) (by linarith) (by linarith))
    linarith

/-! ## Short pieces, where the best rate is 0 -/

/-- **Short pieces about a shape with a best rate of 0** have a ceiling of the second kind that is next to `B^∞`. -/
lemma g_zero_tends (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a B : ℝ} (hin : (a, 0) ∈ gDomain rows) (hle : inRate (gTwo rows) (a, 0) ≤ 0) {η : ℝ} (hη : 0 < η) :
    ∃ δ > 0, ∀ x y, x < y → a - δ < x → y < a + δ → ∃ V, GZeroBound rows (B : EReal) x y V ∧ V ≤ B + η := by
  have h0 : SolvedManyPeaksRows.openFound rows = 0 := hin.resolve_right (lt_irrefl _)
  -- the page's `μ` for a small `K`
  have low := g_bend_zero h hD h0 a
  let E₁ : ℝ → Row → ℝ := fun t row => onEnd (fun q => (1 + t) * ageSize row.aliveAt q a) row.goneBy
  let E₂ : ℝ → Row → ℝ := fun t row => onEnd (fun r => (1 - t) * ageSize row.l r a) row.r
  have lim : Tendsto (fun t => zeroBend rows t (E₁ t) (E₂ t)) (𝓝[>] 0) (𝓝 (sumRows rows fun row => row.n * (1 / 12 * onEnd (fun r => ageSize row.l r a ^ 2) row.r) - 1 / 12 * (row.n * onEnd (fun q => ageSize row.aliveAt q a ^ 2) row.goneBy))) := by
    unfold zeroBend
    simp only [sums_two]
    refine tendsto_sumRows (F := fun row t => 1 / t ^ 2 * onEnd (fun _ => row.n * chiOf (t * E₂ t row)) row.r - 1 / 12 * onEnd (fun _ => row.n * E₁ t row ^ 2) row.goneBy) fun row hr => ?_
    obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
    have t0 : Tendsto (fun t : ℝ => t) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
    refine Tendsto.sub ?_ (Tendsto.const_mul _ ?_)
    · simp only [E₂]
      generalize row.r = r at *
      induction r with
      | top => simp only [gEnd_top, mul_zero]; exact tendsto_const_nhds
      | coe r =>
        simp only [gEnd_coe]
        have hz := ageSize_pos (WithTop.coe_lt_coe.mp hlr) a
        set z := ageSize row.l r a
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
      | top => simp only [gEnd_top, mul_zero]; exact tendsto_const_nhds
      | coe q =>
        simp only [gEnd_coe]
        have := (((t0.const_add 1).mul_const (ageSize row.aliveAt q a)).pow 2).const_mul row.n
        simpa using this
  set Z := (sumRows rows fun row => row.n * (1 / 12 * onEnd (fun r => ageSize row.l r a ^ 2) row.r) - 1 / 12 * (row.n * onEnd (fun q => ageSize row.aliveAt q a ^ 2) row.goneBy)) / 2 with hZ
  have Z0 : 0 < Z := by rw [hZ]; linarith
  obtain ⟨t, hZt, t0, t1⟩ := ((lim.eventually (lt_mem_nhds (show Z < _ by rw [hZ]; linarith))).and (Ioo_mem_nhdsGT (show (0:ℝ) < 1 by norm_num))).exists
  set g := min (t * Z) (min 1 (Z * η)) with hg
  have g0 : 0 < g := lt_min (mul_pos t0 Z0) (lt_min one_pos (mul_pos Z0 hη))
  have g1 : g ≤ t * Z := min_le_left _ _
  have g2 : g ≤ 1 := (min_le_right _ _).trans (min_le_left _ _)
  have g3 : g ≤ Z * η := (min_le_right _ _).trans (min_le_right _ _)
  have gain : g ^ 2 / (2 * zeroBend rows t (E₁ t) (E₂ t)) ≤ η := by
    rw [div_le_iff₀ (by linarith)]
    have : g ^ 2 ≤ g := by nlinarith
    have : Z * η ≤ η * zeroBend rows t (E₁ t) (E₂ t) := by rw [mul_comm]; exact mul_le_mul_of_nonneg_left hZt.le hη.le
    nlinarith
  have cr : ContinuousAt (fun b => inRate (gTwo rows) (b, 0)) a :=
    ContinuousAt.comp (f := fun b : ℝ => (b, (0:ℝ))) (x := a) ((inRate_smooth (isOpen_gDomain rows) (gTwice_smooth h)).continuousOn.continuousAt ((isOpen_gDomain rows).mem_nhds hin)) (by fun_prop)
  have e₁ : ∀ᶠ b in 𝓝 a, inRate (gTwo rows) (b, 0) < g := cr.eventually (gt_mem_nhds (hle.trans_lt g0))
  have e₅ : ∀ᶠ b in 𝓝 a, ∀ row ∈ rows, (∀ q : ℝ, row.goneBy = q → ageSize row.aliveAt q b ≤ E₁ t row) ∧ ∀ r : ℝ, row.r = r → 0 < E₂ t row ∧ E₂ t row ≤ ageSize row.l r b := by
    refine rows_near fun row hr => ?_
    obtain ⟨-, hl, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
    refine Filter.Eventually.and ?_ ?_
    · simp only [E₁]
      generalize row.goneBy = q at *
      induction q with
      | top => exact Eventually.of_forall fun b q hq => absurd hq.symm (WithTop.coe_ne_top)
      | coe q =>
        have hz := ageSize_pos (WithTop.coe_lt_coe.mp hstop) a
        have := (ageSize_near (WithTop.coe_lt_coe.mp hstop) a).eventually (gt_mem_nhds (show ageSize row.aliveAt q a < (1 + t) * ageSize row.aliveAt q a by nlinarith))
        filter_upwards [this] with b hb q' hq
        obtain rfl := WithTop.coe_injective hq
        exact hb.le
    · simp only [E₂]
      generalize row.r = r at *
      induction r with
      | top => exact Eventually.of_forall fun b q hq => absurd hq.symm (WithTop.coe_ne_top)
      | coe r =>
        have hz := ageSize_pos (WithTop.coe_lt_coe.mp hlr) a
        have := (ageSize_near (WithTop.coe_lt_coe.mp hlr) a).eventually (lt_mem_nhds (show (1 - t) * ageSize row.l r a < ageSize row.l r a by nlinarith))
        filter_upwards [this] with b hb r' hr'
        obtain rfl := WithTop.coe_injective hr'
        exact ⟨mul_pos (by linarith) hz, hb.le⟩
  obtain ⟨δ, hδ, near⟩ := Metric.eventually_nhds_iff.mp (e₁.and e₅)
  refine ⟨δ, hδ, fun x y hxy h₁ h₂ => ?_⟩
  have N := fun b (hb : b ∈ Icc x y) => near (y := b) (by rw [Real.dist_eq, abs_lt]; constructor <;> linarith [hb.1, hb.2])
  refine ⟨_, ⟨h0, B, g, rfl, fun b hb => ?_, Or.inr ⟨t, E₁ t, E₂ t, t0, fun b hb row hr => ((N b hb).2 row hr).1, fun b hb row hr => ((N b hb).2 row hr).2, g0, ?_, rfl⟩⟩, by linarith⟩
  · exact (N b hb).1.le
  · exact g1.trans (mul_le_mul_of_nonneg_left hZt.le t0.le)

/-! ## They serve Theorem 1 -/

/-- **The ceilings of the package serve Theorem 1** for a Gompertz (the last sentence of its proof in solved_gompertz.rst): no value on a piece is above its ceiling, and as pieces shrink to a shape the ceilings
tend to no more than the larger of `ℓ*` there and `B^∞`. `best` is `B^∞`: no limit of the likelihood at a rate of 0 is above it (`gomp_limit_not_above`). `top` is any number not below `L`, in the place of infinity. -/
theorem gPieceCeiling_serves (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {best : EReal} (hbest : ∀ b, (b, 0) ∈ gDomain rows → (gTwo rows (b, 0) : EReal) ≤ best) {L top : ℝ}
    (hL : IsLUB (gValues rows) L) (htop : L ≤ top) : GPieceCeiling rows (fun x y => asReal top (gPieceCeiling rows best x y)) best where
  above := fun x y b hxb hby => asReal_ge (gPieceCeiling_above h hD hbest ⟨hxb, hby⟩) (le_trans (((gSame_bound h hD).mpr hL).1 ⟨b, rfl⟩) htop)
  tends := fun b M hM hbM η hη => by
    -- a bound that is a number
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
    rcases g_best_or_zero h hD b with ⟨c₀, h0⟩ | ⟨hin, hle⟩
    · obtain ⟨δ, hδ, hall⟩ := g_line_tends h hD h0 hη
      refine ⟨δ, hδ, fun x y hxy h₁ h₂ => ?_⟩
      obtain ⟨V, hV, hVa⟩ := hall x y hxy h₁ h₂
      exact fin (Or.inl hV) (by linarith) hxy.le
    · have nb : best ≠ ⊥ := fun c => EReal.coe_ne_bot _ (le_bot_iff.mp (c ▸ hbest b hin))
      have nt : best ≠ ⊤ := ne_top_of_le_ne_top (EReal.coe_ne_top M) hbM
      obtain ⟨B, rfl⟩ : ∃ B : ℝ, best = B := ⟨_, (EReal.coe_toReal nt nb).symm⟩
      have := EReal.coe_le_coe_iff.mp hbM
      obtain ⟨δ, hδ, hall⟩ := g_zero_tends h hD (B := B) hin hle hη
      refine ⟨δ, hδ, fun x y hxy h₁ h₂ => ?_⟩
      obtain ⟨V, hV, hVa⟩ := hall x y hxy h₁ h₂
      exact fin (Or.inr hV) (by linarith) hxy.le

end Surpyval.SolvedGompertzPieces

#print axioms Surpyval.SolvedGompertzPieces.gPieceCeiling_above
#print axioms Surpyval.SolvedGompertzPieces.gPieceCeiling_serves
