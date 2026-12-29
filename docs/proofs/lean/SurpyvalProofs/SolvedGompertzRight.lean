import SurpyvalProofs.SolvedGompertzDown
import SurpyvalProofs.SolvedGompertzMethod

/-!
# Theorem 1 of the page on the best Gompertz

`docs/proofs/solved_gompertz.rst`. The method of `SolvedGompertzMethod.lean` on the curve `ℓ*` of the rows (`gHighest`), with any ceiling beyond the lower end that Lemma 2 gives (`EndCeiling`: the least over a few ages `c`, or over all), that of the first page
beyond the upper one (`gUpperCeiling`: a Gompertz that rises is a Weibull on the ages `e ^ y`), and on the pieces any ceilings that do what the page says that the theorem needs (`GPieceCeiling`). Those of Lemma 1 do
(`gomp_second_order_serves`).

* `gomp_right`: when the method stops, `L - ε ≤ H ≤ L`, and no Gompertz has a log-likelihood above `H + ε`, whether its hazard rises, falls or is level.
* `gomp_ends`: it does not go on without end.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzRight

open SolvedGompertzCurve SolvedGompertzDown SolvedGompertzMethod SolvedManyPeaksBest SolvedManyPeaksCeiling SolvedManyPeaksFar SolvedManyPeaksRight
open SolvedManyPeaksMethod (State kept Stops)

variable {rows : List Row}

/-! ## Shapes above 0 -/

lemma onExp_apart (hD : Apart rows) : Apart (rows.map Row.onExp) := by
  obtain ⟨s, e, ⟨r1, m1, s1, l1⟩, ⟨r2, m2, s2, l2⟩, hh⟩ := hD
  refine ⟨exp s, exp e, ⟨_, List.mem_map.mpr ⟨r1, m1, rfl⟩, ?_, exp_lt_exp.mpr l1⟩, ⟨_, List.mem_map.mpr ⟨r2, m2, rfl⟩, ?_, ?_⟩, hh.imp exp_lt_exp.mpr fun ⟨c, k⟩ => ⟨by rw [c], fun row hr => ?_⟩⟩
  · obtain ⟨seen, l, r, n⟩ := r1
    cases seen <;> exact congrArg exp s1
  · obtain ⟨seen, l, r, n⟩ := r2
    cases seen with
    | failedAt x => exact congrArg (WithTop.map exp) s2
    | running x => exact congrArg (WithTop.map exp) s2
    | failedBy x => exact congrArg (WithTop.map exp) s2
    | failedBetween a b => exact congrArg (WithTop.map exp) s2
  · change ((exp e : ℝ) : WithTop ℝ) < r2.r.map exp
    generalize r2.r = r at l2
    induction r with
    | top => exact WithTop.coe_lt_top _
    | coe r => exact WithTop.coe_lt_coe.mpr (exp_lt_exp.mpr (WithTop.coe_lt_coe.mp l2))
  · obtain ⟨row', hr', rfl⟩ := List.mem_map.mp hr
    have := k row' hr'
    obtain ⟨seen, l, r, n⟩ := row'
    cases seen <;> exact this

/-- What a Gompertz and the Weibull on `e ^ y` are apart by: the weighted sum of the ages of the failures at known ages. -/
noncomputable def knownAges (rows : List Row) : ℝ := sumRows rows fun row => row.n * (row.exact * row.aliveAt)

lemma onExp_legal (h : ∀ row ∈ rows, row.Legal) : ∀ row ∈ rows.map Row.onExp, row.Legal := fun row hr => by
  obtain ⟨row', hr', rfl⟩ := List.mem_map.mp hr; exact Row.onExp_legal (h row' hr')

/-- For shapes above 0 the curve is that of the Weibull on `e ^ y`. -/
lemma gHighest_rising (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b : ℝ} (hb : 0 < b) : gHighest rows b = highest (rows.map Row.onExp) b + knownAges rows := by
  have hL := onExp_legal h
  have hA := onExp_apart hD
  have lub : IsLUB ((fun alpha => logLik (rows.map Row.onExp) alpha b) '' Ioi 0) (highest (rows.map Row.onExp) b) :=
    isLUB_csSup ⟨_, 1, mem_Ioi.mpr one_pos, rfl⟩ ⟨highest (rows.map Row.onExp) b, by rintro _ ⟨alpha, ha, rfl⟩; exact logLik_le_highest hL hA ha hb⟩
  refine IsLUB.sSup_eq ⟨?_, fun M hM => ?_⟩
  · rintro _ ⟨k, hk, rfl⟩
    simp only
    rw [gompertz_is_weibull h hb hk]
    have := lub.1 ⟨scaleAt b (k / b), scaleAt_pos (div_pos hk hb), rfl⟩
    unfold knownAges; linarith
  · have : highest (rows.map Row.onExp) b ≤ M - knownAges rows := lub.2 (by
      rintro _ ⟨alpha, ha, rfl⟩
      have ha : 0 < alpha := ha
      have hr : 0 < alpha ^ (-b) := rpow_pos_of_pos ha _
      have := hM ⟨b * alpha ^ (-b), mul_pos hb hr, rfl⟩
      simp only at this ⊢
      rw [gompertz_is_weibull h hb (mul_pos hb hr), mul_div_cancel_left₀ _ hb.ne', scaleAt_rate ha hb] at this
      unfold knownAges; linarith)
    linarith

/-- The ceiling beyond the upper end: that of the first page. -/
noncomputable def gUpperCeiling (rows : List Row) (B : ℝ) : EReal := upperCeiling (rows.map Row.onExp) B + (knownAges rows : EReal)

/-! ## The ceilings of the pieces -/

/-- The curve is continuous over all shapes. -/
lemma gHighest_smooth (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) : Continuous (gHighest rows) := continuous_iff_continuousAt.mpr fun b => by
  obtain ⟨C, -, t, -, hf⟩ := gomp_near_tangent h hD (b₀ := b - 1) (B := b + 1)
  exact (SolvedManyPeaksWeibull.continuous_of_near (d := fun m => SolvedManyPeaksBend.inShape (gTwo rows) (m, t m)) hf).continuousAt (Icc_mem_nhds (by linarith) (by linarith))

/-- What Theorem 1 needs of the ceiling `U x y` of the piece from `x` to `y`. `best` is `B^∞`. -/
structure GPieceCeiling (rows : List Row) (U : ℝ → ℝ → ℝ) (best : EReal) : Prop where
  above : ∀ x y b, x ≤ b → b ≤ y → gHighest rows b ≤ U x y
  tends : ∀ b M, gHighest rows b ≤ M → best ≤ M → ∀ η > 0, ∃ δ > 0, ∀ x y, x < y → b - δ < x → y < b + δ → U x y ≤ M + η

/-- The ceiling of Lemma 1 for every piece: with the slope of the curve, and the least `C` for the piece. -/
noncomputable def gSecondOrder (rows : List Row) (x y : ℝ) : ℝ := ceiling (gHighest rows) (deriv (gHighest rows)) (least (gHighest rows) x y) x y

lemma gomp_enough (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (x y : ℝ) : ∃ C, Enough (gHighest rows) x y C := by
  obtain ⟨C, hC, t, -, hf⟩ := gomp_near_tangent h hD (b₀ := x - 1) (B := y + 1)
  refine ⟨C, hC, fun m hm b hb => ?_⟩
  have := hf m ⟨by linarith [hm.1], by linarith [hm.2]⟩ b ⟨by linarith [hb.1], by linarith [hb.2]⟩
  rwa [slope_is (d := fun m => SolvedManyPeaksBend.inShape (gTwo rows) (m, t m)) hf ⟨by linarith [hm.1], by linarith [hm.2]⟩]

/-- **The ceilings of Lemma 1 do what Theorem 1 needs**, whatever `B^∞` is. -/
theorem gomp_second_order_serves (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (best : EReal) : GPieceCeiling rows (gSecondOrder rows) best where
  above := fun x y b hxb hby => by
    have hE := least_enough (gomp_enough h hD x y)
    rcases (hxb.trans hby).eq_or_lt with e | e
    · subst e
      obtain rfl := le_antisymm hby hxb
      simp [gSecondOrder, ceiling]
    · exact (ceiling_at (fun b hb => hE.2 _ ⟨by linarith, by linarith⟩ b hb) hE.1 e).1 b ⟨hxb, hby⟩
  tends := fun b M hM _ η hη => by
    obtain ⟨C, hC⟩ := gomp_enough h hD (b - 1) (b + 1)
    have hc := ((gHighest_smooth h hD).tendsto b).eventually (gt_mem_nhds (show gHighest rows b < M + η / 2 by linarith))
    obtain ⟨e, he, hnear⟩ := Metric.eventually_nhds_iff.mp hc
    have hsq : 0 < η / 2 / (C + 1) := by have := hC.1; positivity
    refine ⟨min e (min 1 (η / 2 / (C + 1))), lt_min he (lt_min one_pos hsq), fun x y hxy h₁ h₂ => ?_⟩
    set δ := min e (min 1 (η / 2 / (C + 1))) with hδ
    have d₁ : δ ≤ e := min_le_left _ _
    have d₃ : δ ≤ 1 := (min_le_right _ _).trans (min_le_left _ _)
    have d₄ : δ ≤ η / 2 / (C + 1) := (min_le_right _ _).trans (min_le_right _ _)
    have hE' : Enough (gHighest rows) x y C := enough_below hC (by linarith) (by linarith)
    have hE := least_enough ⟨C, hE'⟩
    refine ((ceiling_at (fun b hb => hE.2 _ ⟨by linarith, by linarith⟩ b hb) hE.1 hxy).2 (M + η / 2) fun z hz =>
      (hnear (by rw [Real.dist_eq, abs_lt]; constructor <;> linarith [hz.1, hz.2])).le).trans ?_
    have w₀ : 0 < (y - x) / 2 := by linarith
    have w₁ : (y - x) / 2 ≤ δ := by linarith
    have : least (gHighest rows) x y * ((y - x) / 2) ^ 2 ≤ η / 2 := by
      calc _ ≤ C * ((y - x) / 2) ^ 2 := mul_le_mul_of_nonneg_right (least_le hE') (sq_nonneg _)
        _ ≤ (C + 1) * ((y - x) / 2 * 1) := by
          have : ((y - x) / 2) ^ 2 ≤ (y - x) / 2 * 1 := by rw [sq]; exact mul_le_mul_of_nonneg_left (w₁.trans d₃) w₀.le
          have := hC.1
          exact mul_le_mul (by linarith) (by assumption) (sq_nonneg _) (by linarith)
        _ ≤ (C + 1) * (η / 2 / (C + 1)) := by
          have := hC.1
          exact mul_le_mul_of_nonneg_left (by linarith) (by linarith)
        _ = η / 2 := by have := hC.1; field_simp
    linarith

/-! ## The theorem -/

/-- The curve of the rows, with these ceilings, is one for which the method is right and ends. `best` is `B^∞`: it is not below `R` (`entryLimit`). -/
theorem gomp_ceilings (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {U : ℝ → ℝ → ℝ} {E : ℝ → EReal} {best : EReal} (hU : GPieceCeiling rows U best) (hE : EndCeiling rows E) (hR : entryLimit rows ≤ best) :
    SolvedGompertzMethod.Ceilings (gHighest rows) U (fun v => E (-v)) (gUpperCeiling rows) best where
  smooth := gHighest_smooth h hD
  above := hU.above
  tends := hU.tends
  above₀ := fun v b hv hbv => hE.above (-v) b (by linarith) (by linarith)
  above₁ := fun v b hv hvb => by
    rw [gHighest_rising h hD (hv.trans_le hvb), EReal.coe_add]
    exact add_le_add_left (upper_above (onExp_legal h) hv hvb) _
  tends₀ := fun M _ hbM η hη => by
    obtain ⟨c, hL, near⟩ := hE.near
    have key : ∀ᶠ B : ℝ in atTop, E B ≤ ((M + η : ℝ) : EReal) := by
      filter_upwards [near, down_at_most h hL M (hR.trans hbM) η hη] with B h1 h2 using h1.trans (downAt_le h2)
    exact (tendsto_neg_atBot_atTop (G := ℝ)).eventually key
  tends₁ := fun M hM _ η hη => by
    have h₁ : ∀ᶠ b in atTop, highest (rows.map Row.onExp) b ≤ M - knownAges rows := by
      filter_upwards [hM, eventually_gt_atTop 0] with b h₁ hb
      rw [gHighest_rising h hD hb] at h₁; linarith
    filter_upwards [(upper_tends (onExp_legal h) (onExp_apart hD)).1 _ h₁ η hη] with v hv
    refine (add_le_add_left hv _).trans (le_of_eq ?_)
    rw [← EReal.coe_add]; congr 1; ring
  some₀ := by
    obtain ⟨c, hL, near⟩ := hE.near
    obtain ⟨B, h1, h2⟩ := (near.and (down_shown h hL)).exists
    exact ⟨-B, by linarith [h2.1], by rw [neg_neg]; exact ne_top_of_le_ne_top h2.2.2 h1⟩
  some₁ := by
    obtain ⟨v, hv, hne⟩ := (upper_tends (onExp_legal h) (onExp_apart hD)).2
    exact ⟨v, hv, (EReal.add_lt_top hne (EReal.coe_ne_top _)).ne⟩

/-- The log-likelihoods of all Gompertz. -/
def gValues (rows : List Row) : Set ℝ := {V | ∃ b k, 0 < k ∧ V = gompLogLik rows b k}

lemma gLik_le_highest (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b k : ℝ} (hk : 0 < k) : gompLogLik rows b k ≤ gHighest rows b := by
  obtain ⟨lo, hi, -, -, hbest⟩ := gomp_rate_between h hD (b₀ := b) (B := b)
  obtain ⟨t, -, -, top, hh⟩ := hbest b ⟨le_rfl, le_rfl⟩
  rw [hh, gTwo_eq h b hk]; exact top k hk

/-- `L` is the least upper bound of the log-likelihood and of `ℓ*`. -/
lemma gSame_bound (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {L : ℝ} : IsLUB (range (gHighest rows)) L ↔ IsLUB (gValues rows) L := by
  suffices e : upperBounds (range (gHighest rows)) = upperBounds (gValues rows) by unfold IsLUB; rw [e]
  ext M
  constructor
  · rintro hM _ ⟨b, k, hk, rfl⟩
    exact (gLik_le_highest h hD hk).trans (hM ⟨b, rfl⟩)
  · rintro hM _ ⟨b, rfl⟩
    exact gHighest_le fun k hk => hM ⟨b, k, hk, rfl⟩

/-- The likelihood is bounded: `L` is a number. -/
theorem gomp_bounded (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) : ∃ L, IsLUB (gValues rows) L := by
  have hc := gomp_ceilings h hD (gomp_second_order_serves h hD (entryLimit rows)) (least_serves h) le_rfl
  exact ⟨_, (gSame_bound h hD).mp (isLUB_csSup (range_nonempty _) (line_curve_bounded hc))⟩

variable {U : ℝ → ℝ → ℝ} {E : ℝ → EReal} {best : EReal} {L ε : ℝ}

/-- **Theorem 1** of solved_gompertz.rst, that the method is right: when it stops, `L - ε ≤ H ≤ L`, and no Gompertz, whether its hazard rises, falls or is level, has a log-likelihood above `H + ε`. -/
theorem gomp_right (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (hU : GPieceCeiling rows U best) (hE : EndCeiling rows E) (hR : entryLimit rows ≤ best) (hL : IsLUB (gValues rows) L) (hbest : best ≤ L)
    (hε : 0 < ε) {s t : State} (hs : SolvedGompertzMethod.Begins (gHighest rows) best s)
    (hgo : Relation.ReflTransGen (SolvedGompertzMethod.Goes (gHighest rows) U (fun v => E (-v)) (gUpperCeiling rows) ε) s t)
    {H : ℝ} (hlook : SolvedGompertzMethod.Looked (gHighest rows) t H) (hstop : Stops U (fun v => E (-v)) (gUpperCeiling rows) ε t H) :
    L - ε ≤ H ∧ H ≤ L ∧ ∀ b k, 0 < k → gompLogLik rows b k ≤ H + ε := by
  obtain ⟨h₁, h₂, h₃⟩ := line_method_right (gomp_ceilings h hD hU hE hR) ((gSame_bound h hD).mpr hL) hbest hs hgo hlook hε hstop
  exact ⟨h₂, h₃, fun b k hk => (gLik_le_highest h hD hk).trans (h₁ b)⟩

/-- **Theorem 1** of solved_gompertz.rst, that the method stops: for every `ε > 0` there is no way for it to go on without end, however the values that raise `H` besides are chosen. -/
theorem gomp_ends (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (hU : GPieceCeiling rows U best) (hE : EndCeiling rows E) (hR : entryLimit rows ≤ best) (hL : IsLUB (gValues rows) L) (hbest : best ≤ L) (hε : 0 < ε) :
    ¬∃ s : ℕ → State, SolvedGompertzMethod.Begins (gHighest rows) best (s 0) ∧
      ∀ n, SolvedGompertzMethod.Goes (gHighest rows) U (fun v => E (-v)) (gUpperCeiling rows) ε (s n) (s (n + 1)) :=
  line_method_ends (gomp_ceilings h hD hU hE hR) ((gSame_bound h hD).mpr hL) hbest hε

end Surpyval.SolvedGompertzRight

#print axioms Surpyval.SolvedGompertzRight.gomp_second_order_serves
#print axioms Surpyval.SolvedGompertzRight.gomp_bounded
#print axioms Surpyval.SolvedGompertzRight.gomp_right
#print axioms Surpyval.SolvedGompertzRight.gomp_ends
