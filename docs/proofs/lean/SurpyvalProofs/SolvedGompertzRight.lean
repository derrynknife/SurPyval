import SurpyvalProofs.SolvedGompertzMethod
import SurpyvalProofs.SolvedGompertzFall
import SurpyvalProofs.SolvedManyPeaksRight

/-!
# Theorems 1 and 2 of the page on the solved Gompertz

`docs/proofs/solved_gompertz.rst`. The method of `SolvedGompertzMethod.lean` on the curve `ℓ*` of a Gompertz (`gHighest`), over all shapes. Its ceilings: on a piece any that does what Theorem 1 needs (`GPieces`), as those of Lemma 1 do (`gomp_second_order`); for the shapes far below 0 the least of Lemma 2's over a few ages, the last entry among them (`fallCeiling`);
for the large ones those of a Weibull on the ages `exp y` (`riseCeiling`), as a Gompertz that rises is a Gumbel from the age 0 on.

* `gompertz_right`: when the method stops, `L - ε ≤ H ≤ L`, and no Gompertz has a log-likelihood above `H + ε`. `gompertz_ends`: it stops. `gompertz_bounded`: `L` is a number.
* `gompertz_looks`, `gompertz_looks_peaks`, `gompertz_left_near_best`: Theorem 2.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzRight

open SolvedGompertzRows SolvedGompertzCeiling SolvedGompertzEnds SolvedGompertzMethod SolvedManyPeaksCeiling SolvedManyPeaksBest SolvedManyPeaksRows SolvedManyPeaksRight SolvedManyPeaksFar SolvedManyPeaksWeibull SolvedManyPeaksLooks
open SolvedManyPeaksMethod (State mid halves kept Stops)

variable {rows : List Row}

/-! ## The pieces -/

lemma gomp_enough (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (x y : ℝ) : ∃ C, Enough (gHighest rows) x y C := by
  obtain ⟨C, hC, t, -, hf⟩ := near_tangent_gomp h hD (x - 1) (y + 1)
  refine ⟨C, hC, fun m hm b hb => ?_⟩
  have := hf m ⟨by linarith [hm.1], by linarith [hm.2]⟩ b ⟨by linarith [hb.1], by linarith [hb.2]⟩
  rwa [slope_is (d := fun m => SolvedManyPeaksBend.inShape (gTwo rows) (m, t m)) hf ⟨by linarith [hm.1], by linarith [hm.2]⟩]

lemma gomp_smooth (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) : Continuous (gHighest rows) := continuous_iff_continuousAt.mpr fun b => by
  obtain ⟨C, hC, t, -, hf⟩ := near_tangent_gomp h hD (b - 1) (b + 1)
  exact (continuous_of_near (d := fun m => SolvedManyPeaksBend.inShape (gTwo rows) (m, t m)) hf).continuousAt (Icc_mem_nhds (by linarith) (by linarith))

/-- What Theorem 1 asks of the ceilings of the pieces: they are not below the curve, and as pieces shrink to a shape they tend to no more than the larger of the curve there and `best`. -/
structure GPieces (rows : List Row) (U : ℝ → ℝ → ℝ) (best : EReal) : Prop where
  above : ∀ x y b, x ≤ b → b ≤ y → gHighest rows b ≤ U x y
  tends : ∀ b M, gHighest rows b ≤ M → best ≤ M → ∀ η > 0, ∃ δ > 0, ∀ x y, x < y → b - δ < x → y < b + δ → U x y ≤ M + η

/-- The ceiling of Lemma 1, with the least `C` for the piece. -/
noncomputable def gSecond (rows : List Row) (x y : ℝ) : ℝ := ceiling (gHighest rows) (deriv (gHighest rows)) (least (gHighest rows) x y) x y

/-- **The ceilings of Lemma 1 serve**, whatever `best` is. -/
theorem gomp_second_order (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (best : EReal) : GPieces rows (gSecond rows) best where
  above := fun x y b hxb hby => by
    have hE := least_enough (gomp_enough h hD x y)
    rcases (hxb.trans hby).eq_or_lt with e | e
    · subst e
      obtain rfl := le_antisymm hby hxb
      simp [gSecond, ceiling]
    · exact (ceiling_at (fun b hb => hE.2 _ ⟨by linarith, by linarith⟩ b hb) hE.1 e).1 b ⟨hxb, hby⟩
  tends := fun b M hM _ η hη => by
    obtain ⟨C, hC⟩ := gomp_enough h hD (b - 1) (b + 1)
    have hC0 := hC.1
    have hc := (gomp_smooth h hD).continuousAt.eventually (gt_mem_nhds (show gHighest rows b < M + η / 2 by linarith))
    obtain ⟨e, he, hnear⟩ := Metric.eventually_nhds_iff.mp hc
    have hsq : 0 < η / 2 / (C + 1) := by positivity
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
          exact mul_le_mul (by linarith) (by assumption) (sq_nonneg _) (by linarith)
        _ ≤ (C + 1) * (η / 2 / (C + 1)) := mul_le_mul_of_nonneg_left (by linarith) (by linarith)
        _ = η / 2 := by field_simp
    linarith

/-! ## Shapes far above 0: a Weibull on the ages `exp y` -/

/-- The row on the ages `exp y`; an entry at the age 0 is one at 1. -/
noncomputable def onExp (row : Row) : Row where
  seen := match row.seen with
    | .failedAt x => .failedAt (exp x)
    | .running x => .running (exp x)
    | .failedBy x => .failedBy (exp x)
    | .failedBetween x y => .failedBetween (exp x) (exp y)
  l := exp row.l
  r := row.r.map exp
  n := row.n

lemma exp_lt_end {x : ℝ} {y : WithTop ℝ} : (exp x : WithTop ℝ) < y.map exp ↔ (x : WithTop ℝ) < y := by
  induction y with
  | top => simp
  | coe y => simp only [WithTop.map_coe, WithTop.coe_lt_coe]; exact exp_lt_exp

lemma exp_le_end {x : ℝ} {y : WithTop ℝ} : (exp x : WithTop ℝ) ≤ y.map exp ↔ (x : WithTop ℝ) ≤ y := by
  induction y with
  | top => simp
  | coe y => simp only [WithTop.map_coe, WithTop.coe_le_coe]; exact exp_le_exp

lemma onExp_legal {row : Row} (h : row.Legal) : (onExp row).Legal := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  refine ⟨hn, (exp_pos _).le, ?_⟩
  cases seen <;> simp only [onExp] at h ⊢
  · exact ⟨exp_lt_exp.mpr h.1, exp_le_end.mpr h.2⟩
  · exact ⟨exp_le_exp.mpr h.1, exp_lt_end.mpr h.2⟩
  · exact ⟨exp_lt_exp.mpr h.1, exp_le_end.mpr h.2⟩
  · exact ⟨exp_le_exp.mpr h.1, exp_lt_exp.mpr h.2.1, exp_le_end.mpr h.2.2⟩

lemma onExp_all (h : ∀ row ∈ rows, row.Legal) : ∀ row ∈ rows.map onExp, row.Legal := fun row hr => by
  obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hr; exact onExp_legal (h r hr')

lemma onExp_parts (row : Row) : (onExp row).exact = row.exact ∧ (onExp row).aliveAt = exp row.aliveAt ∧ (onExp row).goneBy = row.goneBy.map exp ∧ (onExp row).l = exp row.l ∧ (onExp row).r = row.r.map exp ∧ (onExp row).n = row.n := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

lemma onEnd_exp (F : ℝ → ℝ) (q : WithTop ℝ) : onEnd F (q.map exp) = onEnd (fun q => F (exp q)) q := by
  induction q with
  | top => rfl
  | coe q => rfl

lemma haz_exp (p q : ℝ) {b : ℝ} (hb : 0 < b) : hazSize (exp p) (exp q) b = spanOf p q b := by
  unfold hazSize spanOf grown
  rw [ite_eq_right hb.ne', ite_eq_right hb.ne', ← exp_mul, ← exp_mul, mul_comm q, mul_comm p]; ring

lemma onExp_apart (hD : Apart rows) : Apart (rows.map onExp) := by
  obtain ⟨s, e, ⟨r1, h1, k1⟩, ⟨r2, h2, k2⟩, h3⟩ := hD
  have st : ∀ row : Row, (onExp row).start = exp row.start := fun row => by obtain ⟨seen, l, r, n⟩ := row; cases seen <;> rfl
  have sp : ∀ row : Row, (onExp row).stop = row.stop.map exp := fun row => by obtain ⟨seen, l, r, n⟩ := row; cases seen <;> rfl
  refine ⟨exp s, exp e, ⟨_, List.mem_map_of_mem h1, ?_, ?_⟩, ⟨_, List.mem_map_of_mem h2, ?_, ?_⟩, ?_⟩
  · rw [st, k1.1]
  · exact exp_lt_exp.mpr k1.2
  · rw [sp, k2.1]; rfl
  · exact exp_lt_end.mpr k2.2
  · rcases h3 with h3 | ⟨h3, h4⟩
    · exact Or.inl (exp_lt_exp.mpr h3)
    · refine Or.inr ⟨by rw [h3], fun row hr => ?_⟩
      obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hr
      rw [(onExp_parts r).1]; exact h4 r hr'

/-- **A Gompertz that rises is a Weibull on the ages** `exp y`, but for the sum of the known ages. -/
theorem rising_same (h : ∀ row ∈ rows, row.Legal) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) : gLik rows b k = logLik (rows.map onExp) (scaleAt b (k / b)) b + sumAges rows := by
  have hW : logLik (rows.map onExp) (scaleAt b (k / b)) b = ((rows.map onExp).map fun row => row.valueAt b k).sum :=
    congrArg List.sum (List.map_congr_left fun row hr => Row.valueAt_eq (onExp_all h row hr) hb hk)
  rw [hW, gLik_val h b hk, List.map_map]
  unfold sumAges
  rw [← List.sum_map_add]
  refine congrArg List.sum (List.map_congr_left fun row _ => ?_)
  obtain ⟨e1, e2, e3, e4, e5, e6⟩ := onExp_parts row
  simp only [Function.comp]
  unfold gVal Row.valueAt
  simp only [e1, e2, e3, e4, e5, e6, onEnd_exp, haz_exp _ _ hb, log_exp]; ring

lemma rising_highest (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b : ℝ} (hb : 0 < b) : gHighest rows b = highest (rows.map onExp) b + sumAges rows := by
  have hE := onExp_all h
  have hDE := onExp_apart hD
  refine (gHighest_lub h hD b).unique ⟨?_, fun M hM => ?_⟩
  · rintro _ ⟨k, hk, rfl⟩
    have hk : 0 < k := hk
    rw [rising_same h hb hk]
    exact add_le_add (logLik_le_highest hE hDE (scaleAt_pos (div_pos hk hb)) hb) le_rfl
  · have : highest (rows.map onExp) b ≤ M - sumAges rows := highest_le' fun alpha ha => by
      have hk : 0 < b * alpha ^ (-b) := mul_pos hb (rpow_pos_of_pos ha _)
      have e := rising_same h hb hk
      rw [mul_div_cancel_left₀ _ hb.ne', scaleAt_rate ha hb] at e
      have k : gLik rows b (b * alpha ^ (-b)) ≤ M := hM ⟨_, hk, rfl⟩
      linarith
    linarith

/-- The ceiling for all shapes from `B` on. -/
noncomputable def riseCeiling (rows : List Row) (B : ℝ) : EReal := upperCeiling (rows.map onExp) B + (sumAges rows : ℝ)

/-! ## Shapes far below 0 -/

open Classical in
/-- **The page's** `E₂`: the least of Lemma 2's ceilings over the ages `A`; none (`⊤`) as long as some exact failure came too soon after its entry for `B`. -/
noncomputable def fallCeiling (rows : List Row) (A : Set ℝ) (v : ℝ) : EReal :=
  if (∀ row ∈ rows, row.exact = 1 → 1 ≤ -v * (row.aliveAt - row.l)) then ⨅ c ∈ A, ((laterSum rows (-v) + entryBest rows (-v) c : ℝ) : EReal) else ⊤

lemma exact_later {row : Row} (h : row.Legal) (he : row.exact = 1) : 0 < row.aliveAt - row.l := by
  obtain ⟨-, -, -, -, -, hkind⟩ := row.parts h
  rcases hkind with ⟨-, -, h3⟩ | ⟨h1, -⟩
  · exact sub_pos.mpr h3
  · rw [h1] at he; exact absurd he (by norm_num)

lemma long_enough (h : ∀ row ∈ rows, row.Legal) : ∀ᶠ B : ℝ in atTop, ∀ row ∈ rows, row.exact = 1 → 1 ≤ B * (row.aliveAt - row.l) := by
  have : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) → ∀ᶠ B : ℝ in atTop, ∀ row ∈ l, row.exact = 1 → 1 ≤ B * (row.aliveAt - row.l) := fun l => by
    induction l with
    | nil => intro _; simp
    | cons x l ih =>
      intro hl
      have one : ∀ᶠ B : ℝ in atTop, x.exact = 1 → 1 ≤ B * (x.aliveAt - x.l) := by
        by_cases he : x.exact = 1
        · exact ((tendsto_id.atTop_mul_const (exact_later (h x (hl x List.mem_cons_self)) he)).eventually_ge_atTop 1).mono fun B hB _ => hB
        · exact Eventually.of_forall fun _ e => absurd e he
      filter_upwards [one, ih fun y hy => hl y (List.mem_cons_of_mem _ hy)] with B h1 h2 row hr
      rcases List.mem_cons.mp hr with rfl | hr
      exacts [h1, h2 row hr]
  exact this rows fun _ h => h

lemma fall_above (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (A : Set ℝ) {v b : ℝ} (hv : v < 0) (hb : b ≤ v) : (gHighest rows b : EReal) ≤ fallCeiling rows A v := by
  classical
  unfold fallCeiling
  split_ifs with hd
  · refine le_iInf₂ fun c _ => EReal.coe_le_coe_iff.mpr ((gHighest_lub h hD b).2 ?_)
    rintro _ ⟨k, hk, rfl⟩
    have hB : 0 < -v := by linarith
    exact fall_ceiling h hB hd c (fun Λ hΛ => entryBest_ge h hB c hΛ) (by linarith) hk
  · exact le_top

/-! ## Theorem 1 -/

/-- The curve and its ceilings are such that the method is right and ends: for ages `A` with the last entry `c` among them, and any `best` that is not below `R`. -/
theorem gomp_ceilings (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {U : ℝ → ℝ → ℝ} {best : EReal} (hU : GPieces rows U best) {A : Set ℝ} {c : ℝ} (hA : c ∈ A) (hc : LastEntry rows c)
    (hR : entryOrNever rows c ≤ best) : Ceilings (gHighest rows) U (fallCeiling rows A) (riseCeiling rows) best where
  smooth := gomp_smooth h hD
  above := hU.above
  tends := hU.tends
  above₀ := fun _ _ hv hb => fall_above h hD A hv hb
  above₁ := fun v b hv hb => by
    rw [rising_highest h hD (hv.trans_le hb), EReal.coe_add]
    exact add_le_add (upper_above (onExp_all h) hv hb) le_rfl
  tends₀ := fun M _ hM η hη => by
    have t : Tendsto (fun v : ℝ => -v) atBot atTop := tendsto_neg_atBot_atTop
    filter_upwards [t.eventually (long_enough h), t.eventually (fall_limit h hc (hR.trans hM) hη)] with v h1 h2
    unfold fallCeiling
    rw [ite_eq_left h1]
    exact (iInf₂_le c hA).trans (EReal.coe_le_coe_iff.mpr h2)
  tends₁ := fun M hM _ η hη => by
    have := (upper_tends (onExp_all h) (onExp_apart hD)).1 (M - sumAges rows) (by
      filter_upwards [hM, eventually_gt_atTop 0] with b h1 h2
      rw [rising_highest h hD h2] at h1; linarith) η hη
    filter_upwards [this] with v hv
    unfold riseCeiling
    refine (add_le_add hv le_rfl).trans ?_
    rw [← EReal.coe_add, EReal.coe_le_coe_iff]; linarith
  some₀ := by
    obtain ⟨B, h1, h2⟩ := ((long_enough h).and (eventually_gt_atTop 0)).exists
    refine ⟨-B, by linarith, ne_of_lt ?_⟩
    unfold fallCeiling
    rw [ite_eq_left (by simpa using h1)]
    exact (iInf₂_le c hA).trans_lt (EReal.coe_lt_top _)
  some₁ := by
    obtain ⟨v, hv, hne⟩ := (upper_tends (onExp_all h) (onExp_apart hD)).2
    refine ⟨v, hv, fun e => hne ?_⟩
    unfold riseCeiling at e
    by_contra hh
    exact absurd e (EReal.add_ne_top hh (EReal.coe_ne_top _))

/-- All that the likelihood is anywhere. -/
def gValues (rows : List Row) : Set ℝ := {V | ∃ b k, 0 < k ∧ V = gLik rows b k}

lemma gomp_bound (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {L : ℝ} : IsLUB (range (gHighest rows)) L ↔ IsLUB (gValues rows) L := by
  suffices e : upperBounds (range (gHighest rows)) = upperBounds (gValues rows) by unfold IsLUB; rw [e]
  ext M
  constructor
  · rintro hM _ ⟨b, k, hk, rfl⟩
    exact ((gHighest_lub h hD b).1 ⟨k, hk, rfl⟩).trans (hM ⟨b, rfl⟩)
  · rintro hM _ ⟨b, rfl⟩
    exact (gHighest_lub h hD b).2 (by rintro _ ⟨k, hk, rfl⟩; exact hM ⟨b, k, hk, rfl⟩)

/-- **The likelihood of a Gompertz has a least upper bound** where (D) holds. -/
theorem gompertz_bounded (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {c : ℝ} (hc : LastEntry rows c) : ∃ L, IsLUB (gValues rows) L :=
  ⟨_, (gomp_bound h hD).mp (isLUB_csSup ⟨_, 0, rfl⟩ (line_bounded (gomp_ceilings h hD (gomp_second_order h hD (entryOrNever rows c)) (mem_singleton c) hc le_rfl)))⟩

variable {U : ℝ → ℝ → ℝ} {best : EReal} {A : Set ℝ} {c L ε : ℝ}

/-- **Theorem 1** of solved_gompertz.rst, that the method is right: when it stops, `L - ε ≤ H ≤ L`, and no Gompertz, whether its hazard rises, falls or is level, has a log-likelihood above `H + ε`. -/
theorem gompertz_right (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (hU : GPieces rows U best) (hA : c ∈ A) (hc : LastEntry rows c) (hR : entryOrNever rows c ≤ best) (hL : IsLUB (gValues rows) L) (hbest : best ≤ L)
    (hε : 0 < ε) {s t : State} (hs : Begins (gHighest rows) best s) (hgo : Relation.ReflTransGen (Goes (gHighest rows) U (fallCeiling rows A) (riseCeiling rows) ε) s t)
    {H : ℝ} (hlook : Looked (gHighest rows) t H) (hstop : Stops U (fallCeiling rows A) (riseCeiling rows) ε t H) :
    L - ε ≤ H ∧ H ≤ L ∧ ∀ b k, 0 < k → gLik rows b k ≤ H + ε := by
  obtain ⟨h₁, h₂, h₃⟩ := line_right (gomp_ceilings h hD hU hA hc hR) ((gomp_bound h hD).mpr hL) hbest hs hgo hlook hε hstop
  exact ⟨h₂, h₃, fun b k hk => ((gHighest_lub h hD b).1 ⟨k, hk, rfl⟩).trans (h₁ b)⟩

/-- **Theorem 1** of solved_gompertz.rst, that the method stops, for every `ε > 0`. -/
theorem gompertz_ends (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (hU : GPieces rows U best) (hA : c ∈ A) (hc : LastEntry rows c) (hR : entryOrNever rows c ≤ best) (hL : IsLUB (gValues rows) L) (hbest : best ≤ L) (hε : 0 < ε) :
    ¬∃ s : ℕ → State, Begins (gHighest rows) best (s 0) ∧ ∀ n, Goes (gHighest rows) U (fallCeiling rows A) (riseCeiling rows) ε (s n) (s (n + 1)) :=
  line_ends (gomp_ceilings h hD hU hA hc hR) ((gomp_bound h hD).mpr hL) hbest hε

end Surpyval.SolvedGompertzRight

#print axioms Surpyval.SolvedGompertzRight.gomp_second_order
#print axioms Surpyval.SolvedGompertzRight.rising_same
#print axioms Surpyval.SolvedGompertzRight.gomp_ceilings
#print axioms Surpyval.SolvedGompertzRight.gompertz_bounded
#print axioms Surpyval.SolvedGompertzRight.gompertz_right
#print axioms Surpyval.SolvedGompertzRight.gompertz_ends
