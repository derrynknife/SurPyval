import SurpyvalProofs.SolvedGompertzRows

/-!
# Lemma 1 of the page on the solved Gompertz

`docs/proofs/solved_gompertz.rst`, Lemma 1 (a) and (b). In the shape `b`, any number, and the rate `k` the log-likelihood is a number of units times `log k` plus a function with two derivatives everywhere (`gTwo`, `gTwo_smooth`). At each shape it bends down in the rate (`one_rate`), and on any closed stretch of shapes, 0 in it or not, the best rates
are between two numbers (`rate_between_line`). So the highest value at each shape stays within `C (b - m) ^ 2 / 2` of its tangent at `m` (`near_tangent_gomp`), with one `C` for the stretch, and each piece has a ceiling that is too high by `C h ^ 2` at most (`piece_ceiling_gomp`).
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzCeiling

open SolvedGompertzRows SolvedManyPeaksCeiling SolvedManyPeaksBest SolvedManyPeaksBend SolvedManyPeaksRows

/-- The integral of `exp (b t)` from `p` to `q`. -/
noncomputable def spanOf (p q b : ℝ) : ℝ := grown b q - grown b p

lemma span_haz (p q b : ℝ) : hazSize (grown b p) (grown b q) 1 = spanOf p q b := by unfold hazSize spanOf; rw [rpow_one, rpow_one, div_one]

lemma span_share (p q b : ℝ) : spanOf p q b = exp (b * q) * (q - p) * share (b * (q - p)) := by
  unfold spanOf grown
  by_cases hb : b = 0
  · subst hb; simp [share_zero]
  by_cases hq : q = p
  · subst hq; simp
  have hz : b * (q - p) ≠ 0 := mul_ne_zero hb (sub_ne_zero.mpr hq)
  rw [ite_eq_right hb, ite_eq_right hb, share_eq hz]
  have e : exp (-(b * (q - p))) = exp (b * p) / exp (b * q) := by rw [← exp_sub]; congr 1; ring
  rw [e]
  have := (exp_pos (b * q)).ne'
  have := sub_ne_zero.mpr hq
  field_simp; ring

lemma span_pos {p q : ℝ} (h : p < q) (b : ℝ) : 0 < spanOf p q b := sub_pos.mpr (grown_mono b h)

lemma span_nonneg {p q : ℝ} (h : p ≤ q) (b : ℝ) : 0 ≤ spanOf p q b := sub_nonneg.mpr ((grown_mono b).monotone h)

lemma span_smooth (p q : ℝ) : ContDiff ℝ 2 (spanOf p q) := by
  have : spanOf p q = fun b => exp (b * q) * (q - p) * share (b * (q - p)) := funext (span_share p q)
  rw [this]
  exact ((contDiff_exp.comp (contDiff_id.mul contDiff_const)).mul contDiff_const).mul (share_smooth.comp (contDiff_id.mul contDiff_const))

/-- What a row adds, but for the part with `log k`. -/
noncomputable def gPart (row : Row) (z : ℝ × ℝ) : ℝ :=
  row.n * (row.exact * (z.1 * row.aliveAt) - z.2 * spanOf row.l row.aliveAt z.1 +
    onEnd (fun q => log (spanOf row.aliveAt q z.1) + logShare (z.2 * spanOf row.aliveAt q z.1)) row.goneBy -
    onEnd (fun r => log (spanOf row.l r z.1) + logShare (z.2 * spanOf row.l r z.1)) row.r)

lemma onEnd_age (F : ℝ → ℝ) (b : ℝ) (q : WithTop ℝ) : onEnd F (ageOf b q) = onEnd (fun q => F (grown b q)) q := by
  induction q with
  | top => rfl
  | coe q => rfl

lemma stretched_parts (b : ℝ) (row : Row) : (stretched b row).exact = row.exact ∧ (stretched b row).aliveAt = grown b row.aliveAt ∧ (stretched b row).goneBy = ageOf b row.goneBy ∧ (stretched b row).l = grown b row.l ∧
    (stretched b row).r = ageOf b row.r ∧ (stretched b row).n = row.n := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

lemma part_same (row : Row) (b k : ℝ) : gPart row (b, k) = Row.smoothPart (stretched b row) (1, k) + b * (row.n * (row.exact * row.aliveAt)) := by
  obtain ⟨e1, e2, e3, e4, e5, e6⟩ := stretched_parts b row
  unfold gPart Row.smoothPart
  simp only [e1, e2, e3, e4, e5, e6, onEnd_age, span_haz]; ring

lemma openFound_same (row : Row) (b : ℝ) : Row.openFound (stretched b row) = Row.openFound row := by
  obtain ⟨e1, e2, e3, e4, e5, e6⟩ := stretched_parts b row
  unfold Row.openFound
  simp only [e1, e3, e5, e6, onEnd_age]

lemma openFounds_same (rows : List Row) (b : ℝ) : openFound (rows.map (stretched b)) = openFound rows := by
  unfold openFound sumRows; rw [List.map_map]; congr 1
  exact List.map_congr_left fun row _ => openFound_same row b

/-- The log-likelihood in the shape and the rate. -/
noncomputable def gTwo (rows : List Row) (z : ℝ × ℝ) : ℝ := openFound rows * log z.2 + (rows.map fun row => gPart row z).sum

/-- Where it has two derivatives: everywhere, if no unit is known to have failed in a window without an end; else at the rates above 0. -/
def gDomain (rows : List Row) : Set (ℝ × ℝ) := {z | openFound rows = 0 ∨ 0 < z.2}

lemma isOpen_gDomain (rows : List Row) : IsOpen (gDomain rows) := by
  by_cases h : openFound rows = 0
  · have : gDomain rows = univ := by ext z; simp [gDomain, h]
    rw [this]; exact isOpen_univ
  · have : gDomain rows = {z : ℝ × ℝ | 0 < z.2} := by ext z; simp [gDomain, h]
    rw [this]; exact isOpen_lt continuous_const continuous_snd

lemma gTwo_same (rows : List Row) (b k : ℝ) : gTwo rows (b, k) = inTwo (rows.map (stretched b)) (1, k) + b * sumAges rows := by
  unfold gTwo inTwo
  rw [openFounds_same]
  have : (rows.map fun row => gPart row (b, k)).sum = smoothPart (rows.map (stretched b)) (1, k) + b * sumAges rows := by
    unfold smoothPart sumRows sumAges
    rw [List.map_map]
    induction rows with
    | nil => simp
    | cons row rows ih => simp only [List.map_cons, List.sum_cons, Function.comp] at ih ⊢; rw [ih, part_same]; ring
  rw [this]; ring

lemma gTwo_eq {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (b : ℝ) {k : ℝ} (hk : 0 < k) : gTwo rows (b, k) = gLik rows b k := by
  rw [gTwo_same, gomp_lik h b hk, ← inTwo_eq (all_legal h b) one_pos hk]
  congr 2
  unfold scaleAt; rw [div_one, div_one, rpow_neg_one, one_div]

lemma gPart_smooth {row : Row} (h : row.Legal) : ContDiff ℝ 2 (gPart row) := by
  obtain ⟨-, hl, hla, hag, hlr, -⟩ := row.parts h
  have sp : ∀ p q : ℝ, ContDiff ℝ 2 fun z : ℝ × ℝ => spanOf p q z.1 := fun p q => (span_smooth p q).comp contDiff_fst
  have ends : ∀ (p : ℝ) (q : WithTop ℝ), (p : WithTop ℝ) < q → ContDiff ℝ 2 fun z : ℝ × ℝ => onEnd (fun q => log (spanOf p q z.1) + logShare (z.2 * spanOf p q z.1)) q := fun p q hpq => by
    induction q with
    | top => exact contDiff_const
    | coe q => exact ((sp p q).log fun z => (span_pos (WithTop.coe_lt_coe.mp hpq) z.1).ne').add (logShare_smooth.comp (contDiff_snd.mul (sp p q)))
  exact contDiff_const.mul (((contDiff_const.mul (contDiff_fst.mul contDiff_const)).sub (contDiff_snd.mul (sp _ _))).add (ends _ _ hag) |>.sub (ends _ _ hlr))

lemma parts_smooth {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : ContDiff ℝ 2 fun z => (rows.map fun row => gPart row z).sum := by
  induction rows with
  | nil => exact contDiff_const (c := (0:ℝ))
  | cons row rows ih =>
    have : (fun z => ((row :: rows).map fun row => gPart row z).sum) = fun z => gPart row z + (rows.map fun row => gPart row z).sum := by funext z; simp
    rw [this]; exact (gPart_smooth (h row List.mem_cons_self)).add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))

theorem gTwo_smooth {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : ContDiffOn ℝ 2 (gTwo rows) (gDomain rows) := by
  by_cases h0 : openFound rows = 0
  · refine (parts_smooth h).contDiffOn.congr fun z _ => ?_
    simp [gTwo, h0]
  · refine (contDiffOn_const.mul (contDiff_snd.contDiffOn.log fun z hz => ?_)).add (parts_smooth h).contDiffOn
    have : 0 < z.2 := hz.resolve_left h0
    exact this.ne'

lemma two_steps {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : ContDiffOn ℝ ((1:ℕ) + 1) (gTwo rows) (gDomain rows) := by simpa [one_add_one_eq_two] using gTwo_smooth h

lemma gTwo_deriv {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {b k : ℝ} (hz : (b, k) ∈ gDomain rows) :
    HasDerivAt (fun k => gTwo rows (b, k)) (inRate (gTwo rows) (b, k)) k ∧ HasDerivAt (fun k => inRate (gTwo rows) (b, k)) (inRate (inRate (gTwo rows)) (b, k)) k :=
  ⟨hasDeriv_inRate (isOpen_gDomain rows) ((gTwo_smooth h).of_le one_le_two) hz, hasDeriv_inRate (isOpen_gDomain rows) (inRate_smooth (isOpen_gDomain rows) (two_steps h)) hz⟩

lemma domain_same {rows : List Row} (b : ℝ) {k : ℝ} : (1, k) ∈ domain (rows.map (stretched b)) ↔ (b, k) ∈ gDomain rows := by
  unfold domain gDomain; simp only [mem_setOf_eq, openFounds_same]; simp

/-- The slopes in the rate are those of the Weibull with the shape 1. -/
lemma rate_same {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {b k : ℝ} (hz : (b, k) ∈ gDomain rows) :
    inRate (gTwo rows) (b, k) = inRate (inTwo (rows.map (stretched b))) (1, k) ∧ inRate (inRate (gTwo rows)) (b, k) = inRate (inRate (inTwo (rows.map (stretched b)))) (1, k) := by
  have hs := all_legal h b
  have first : ∀ k, (b, k) ∈ gDomain rows → inRate (gTwo rows) (b, k) = inRate (inTwo (rows.map (stretched b))) (1, k) := fun k hz => by
    have d := (inTwo_deriv hs ((domain_same b).mpr hz)).1.add_const (b * sumAges rows)
    refine (gTwo_deriv h hz).1.unique (d.congr_of_eventuallyEq (Eventually.of_forall fun k => gTwo_same rows b k))
  refine ⟨first k hz, ?_⟩
  have near : ∀ᶠ k' in 𝓝 k, (b, k') ∈ gDomain rows := (Continuous.prodMk_right b).continuousAt.eventually ((isOpen_gDomain rows).mem_nhds hz)
  exact (gTwo_deriv h hz).2.unique ((inTwo_deriv hs ((domain_same b).mpr hz)).2.congr_of_eventuallyEq (near.mono fun k' hk' => first k' hk'))

/-- (D) holds for the stretched rows too. -/
lemma apart_same {rows : List Row} (hD : Apart rows) (b : ℝ) : Apart (rows.map (stretched b)) := by
  obtain ⟨s, e, ⟨r1, h1, k1⟩, ⟨r2, h2, k2⟩, h3⟩ := hD
  have st : ∀ row : Row, (stretched b row).start = grown b row.start := fun row => by obtain ⟨seen, l, r, n⟩ := row; cases seen <;> rfl
  have sp : ∀ row : Row, (stretched b row).stop = ageOf b row.stop := fun row => by obtain ⟨seen, l, r, n⟩ := row; cases seen <;> rfl
  refine ⟨grown b s, grown b e, ⟨_, List.mem_map_of_mem h1, ?_, ?_⟩, ⟨_, List.mem_map_of_mem h2, ?_, ?_⟩, ?_⟩
  · rw [st, k1.1]
  · exact grown_mono b k1.2
  · rw [sp, k2.1]; rfl
  · exact (ageOf_lt b).mpr k2.2
  · rcases h3 with h3 | ⟨h3, h4⟩
    · exact Or.inl (grown_mono b h3)
    · refine Or.inr ⟨by rw [h3], fun row hr => ?_⟩
      obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hr
      rw [(stretched_parts b r).1]; exact h4 r hr'

/-- **Lemma 1 (a)**: at each shape the likelihood bends down in the rate, at a rate of 0 too where it is defined there. So one rate at most is best. -/
theorem one_rate {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b k : ℝ} (hk : 0 ≤ k) (hz : (b, k) ∈ gDomain rows) : inRate (inRate (gTwo rows)) (b, k) < 0 := by
  rw [(rate_same h hz).2]
  exact inRate_bends_down (all_legal h b) (apart_same hD b) one_pos hk ((domain_same b).mpr hz)

lemma before_same {rows : List Row} (b : ℝ) : before (rows.map (stretched b)) 1 = (rows.map fun row => row.n * spanOf row.l row.aliveAt b).sum := by
  unfold before sumRows; rw [List.map_map]; congr 1
  refine List.map_congr_left fun row _ => ?_
  obtain ⟨e1, e2, e3, e4, e5, e6⟩ := stretched_parts b row
  simp only [Function.comp, e2, e4, e6, span_haz]

lemma allFound_same {rows : List Row} (b : ℝ) : allFound (rows.map (stretched b)) = allFound rows := by
  unfold allFound sumRows; rw [List.map_map]; congr 1
  refine List.map_congr_left fun row _ => ?_
  obtain ⟨e1, e2, e3, e4, e5, e6⟩ := stretched_parts b row
  simp only [Function.comp, e1, e3, e6, onEnd_age]

/-- On a closed stretch of shapes the best rates are between two numbers, and the highest value is had there, the rate 0 standing for the limit. -/
theorem rate_between_line {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (b₀ B : ℝ) :
    ∃ lo hi, Icc b₀ B ×ˢ Icc lo hi ⊆ gDomain rows ∧ 0 ≤ lo ∧ ∀ b ∈ Icc b₀ B, ∃ t ∈ Icc lo hi, (∀ θ ∈ Icc lo hi, gTwo rows (b, θ) ≤ gTwo rows (b, t)) ∧ IsLUB (gLik rows b '' Ioi 0) (gTwo rows (b, t)) := by
  rcases (Icc b₀ B).eq_empty_or_nonempty with hE | hne
  · exact ⟨0, 0, by simp [hE], le_rfl, by simp [hE]⟩
  have hN := openFound_nonneg h
  -- the upper number
  have cB : Continuous fun b => before (rows.map (stretched b)) 1 := by
    have : (fun b => before (rows.map (stretched b)) 1) = fun b => (rows.map fun row => row.n * spanOf row.l row.aliveAt b).sum := funext fun b => before_same b
    rw [this]
    have : ∀ l : List Row, Continuous fun b => (l.map fun row => row.n * spanOf row.l row.aliveAt b).sum := fun l => by
      induction l with
      | nil => exact continuous_const
      | cons row l ih => simp only [List.map_cons, List.sum_cons]; exact (continuous_const.mul (span_smooth _ _).continuous).add ih
    exact this rows
  obtain ⟨bA, hbA, least⟩ := isCompact_Icc.exists_isMinOn hne cB.continuousOn
  have hA : 0 < before (rows.map (stretched bA)) 1 := before_pos (all_legal h bA) (apart_same hD bA) one_pos
  have hF : 0 ≤ allFound rows := List.sum_nonneg fun x hx => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
    have hn := (row.parts (h row hr)).1
    refine mul_nonneg hn.le (add_nonneg ?_ (onEnd_nonneg fun _ _ => zero_le_one))
    unfold Row.exact; split <;> norm_num
  set hi := (allFound rows + 1) / before (rows.map (stretched bA)) 1 with hhi
  have hhi0 : 0 < hi := by positivity
  have pos : ∀ {b k : ℝ}, 0 < k → (b, k) ∈ gDomain rows := fun hk => Or.inr hk
  have down : ∀ b ∈ Icc b₀ B, ∀ k, hi ≤ k → inRate (gTwo rows) (b, k) < 0 := by
    intro b hb k hk
    have hk0 := hhi0.trans_le hk
    rw [(rate_same h (pos hk0)).1]
    have h₁ := slope_le (all_legal h b) one_pos hk0
    rw [allFound_same] at h₁
    have h₂ : before (rows.map (stretched bA)) 1 ≤ before (rows.map (stretched b)) 1 := least hb
    have h₃ : allFound rows + 1 ≤ k * before (rows.map (stretched b)) 1 := by
      calc allFound rows + 1 = hi * before (rows.map (stretched bA)) 1 := by rw [hhi, div_mul_cancel₀ _ hA.ne']
        _ ≤ _ := mul_le_mul hk h₂ hA.le hk0.le
    exact neg_of_mul_neg_left (by linarith) hk0.le
  -- the lower one
  obtain ⟨lo, hlo0, hlohi, hdom, up⟩ : ∃ lo, 0 ≤ lo ∧ lo ≤ hi ∧ Icc b₀ B ×ˢ Icc lo hi ⊆ gDomain rows ∧ ∀ b ∈ Icc b₀ B, ∀ k, 0 < k → k < lo → 0 < inRate (gTwo rows) (b, k) := by
    rcases hN.eq_or_lt with h0 | h0
    · exact ⟨0, le_rfl, hhi0.le, fun z _ => Or.inl h0.symm, fun b _ k hk hk' => absurd hk hk'.not_gt⟩
    · have sm := parts_smooth h
      set P : ℝ × ℝ → ℝ := fun z => (rows.map fun row => gPart row z).sum with hP
      have hs : ContDiffOn ℝ ((1:ℕ) + 1) P univ := by simpa [one_add_one_eq_two] using sm.contDiffOn
      have hc : ContinuousOn (inRate P) univ := (inRate_smooth isOpen_univ hs).continuousOn
      obtain ⟨M, hM⟩ := (isCompact_Icc.prod (isCompact_Icc (a := (0:ℝ)) (b := hi))).exists_bound_of_continuousOn (hc.mono (subset_univ (Icc b₀ B ×ˢ Icc 0 hi)))
      have hM0 : 0 ≤ M := (norm_nonneg _).trans (hM (bA, 0) ⟨hbA, le_rfl, hhi0.le⟩)
      set lo := min hi (openFound rows / (M + 1))
      have hlo : 0 < lo := lt_min hhi0 (by positivity)
      refine ⟨lo, hlo.le, min_le_left _ _, fun z hz => Or.inr (hlo.trans_le hz.2.1), fun b hb k hk hk' => ?_⟩
      have h₁ : HasDerivAt (fun k => gTwo rows (b, k)) (openFound rows * k⁻¹ + inRate P (b, k)) k :=
        ((hasDerivAt_log hk.ne').const_mul _).add (hasDeriv_inRate isOpen_univ (sm.contDiffOn.of_le one_le_two) (mem_univ _))
      rw [(gTwo_deriv h (pos hk)).1.unique h₁]
      have h₂ := (abs_le.mp (hM (b, k) ⟨hb, hk.le, hk'.le.trans (min_le_left _ _)⟩)).1
      have h₃ : M + 1 < openFound rows * k⁻¹ := by
        rw [← div_eq_mul_inv, lt_div_iff₀ hk]
        have := hk'.trans_le (min_le_right _ _)
        rw [lt_div_iff₀ (by positivity)] at this
        linarith
      linarith
  refine ⟨lo, hi, hdom, hlo0, fun b hb => ?_⟩
  have cont : ContinuousOn (fun k => gTwo rows (b, k)) (Icc lo hi) := (gTwo_smooth h).continuousOn.comp (by fun_prop) fun k hk => hdom ⟨hb, hk⟩
  obtain ⟨t, ht, top⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hlohi) cont
  have der : ∀ x, 0 < x → HasDerivAt (fun k => gTwo rows (b, k)) (inRate (gTwo rows) (b, x)) x := fun x hx => (gTwo_deriv h (pos hx)).1
  have all : ∀ k, 0 < k → gTwo rows (b, k) ≤ gTwo rows (b, t) := by
    intro k hk
    rcases lt_or_ge k lo with h₁ | h₁
    · have := falls_to (g := fun k => -gTwo rows (b, k)) h₁.le (fun x hx => (der x (hk.trans_le hx.1)).neg.continuousAt.continuousWithinAt)
        (fun x hx => (der x (hk.trans hx.1)).neg) (fun x hx => by linarith [up b hb x (hk.trans hx.1) hx.2])
      exact (neg_le_neg_iff.mp this).trans (top (left_mem_Icc.mpr hlohi))
    · rcases le_or_gt k hi with h₂ | h₂
      · exact top ⟨h₁, h₂⟩
      · have := falls_to h₂.le (fun x hx => (der x (hhi0.trans_le hx.1)).continuousAt.continuousWithinAt) (fun x hx => der x (hhi0.trans hx.1)) (fun x hx => (down b hb x hx.1.le).le)
        exact this.trans (top (right_mem_Icc.mpr hlohi))
  refine ⟨t, ht, fun θ hθ => top hθ, ?_, fun M hM => ?_⟩
  · rintro _ ⟨k, hk, rfl⟩
    rw [← gTwo_eq h b hk]; exact all k hk
  · have reach : ∀ k, 0 < k → gTwo rows (b, k) ≤ M := fun k hk => by rw [gTwo_eq h b hk]; exact hM ⟨k, hk, rfl⟩
    rcases (hlo0.trans ht.1).eq_or_lt with h0 | h0
    · -- a rate of 0: the limit
      have hc : ContinuousAt (fun k => gTwo rows (b, k)) t := (gTwo_deriv h (hdom ⟨hb, ht⟩)).1.continuousAt
      refine le_of_tendsto (hc.continuousWithinAt (s := Ioi t)) ?_
      filter_upwards [self_mem_nhdsWithin] with k hk
      exact reach k (h0 ▸ hk)
    · exact reach t h0

/-- `ℓ*(b)` is a least upper bound: the likelihood has one at each shape. -/
theorem gHighest_lub {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (b : ℝ) : IsLUB (gLik rows b '' Ioi 0) (gHighest rows b) := by
  obtain ⟨lo, hi, -, -, k⟩ := rate_between_line h hD b b
  obtain ⟨t, -, -, l⟩ := k b (left_mem_Icc.mpr le_rfl)
  unfold gHighest; rw [l.sSup_eq]; exact l

/-- **Lemma 1 (b)**, what the ceiling rests on: on a closed stretch of shapes, 0 in it or not, `ℓ*` is within `C (b - m) ^ 2 / 2` of the tangent at each `m`, whose slope is that of the likelihood in the shape at the best rate. -/
theorem near_tangent_gomp {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (b₀ B : ℝ) :
    ∃ C, 0 ≤ C ∧ ∃ t : ℝ → ℝ, (∀ m ∈ Icc b₀ B, 0 ≤ t m ∧ (m, t m) ∈ gDomain rows ∧ gHighest rows m = gTwo rows (m, t m)) ∧
      ∀ m ∈ Icc b₀ B, ∀ b ∈ Icc b₀ B, |gHighest rows b - (gHighest rows m + inShape (gTwo rows) (m, t m) * (b - m))| ≤ C / 2 * (b - m) ^ 2 := by
  obtain ⟨lo, hi, hdom, hlo, hbest⟩ := rate_between_line h hD b₀ B
  choose! t ht top hl using hbest
  have hh : ∀ m ∈ Icc b₀ B, gHighest rows m = gTwo rows (m, t m) := fun m hm => (hl m hm).sSup_eq
  obtain ⟨C, hC, hcurve⟩ := curve_near_tangent (isOpen_gDomain rows) (gTwo_smooth h) hdom (fun z hz => one_rate h hD (hlo.trans hz.2.1) (hdom hz)) ht top
  refine ⟨C, hC, t, fun m hm => ⟨hlo.trans (ht m hm).1, hdom ⟨hm, ht m hm⟩, hh m hm⟩, fun m hm b hb => ?_⟩
  rw [hh m hm, hh b hb]
  exact hcurve m hm b hb

/-- **Lemma 1 (b), the ceiling** of every piece of the stretch: the value in the middle, the slope there times the half length, and `C h ^ 2 / 2`. It is not below `ℓ*` on the piece, and above its highest value there by `C h ^ 2` at most. -/
theorem piece_ceiling_gomp {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (b₀ B : ℝ) :
    ∃ C, 0 ≤ C ∧ ∃ d : ℝ → ℝ, ∀ x y, b₀ ≤ x → x < y → y ≤ B → (∀ b ∈ Icc x y, gHighest rows b ≤ ceiling (gHighest rows) d C x y) ∧
      ∀ M, (∀ b ∈ Icc x y, gHighest rows b ≤ M) → ceiling (gHighest rows) d C x y ≤ M + C * ((y - x) / 2) ^ 2 := by
  obtain ⟨C, hC, t, -, hf⟩ := near_tangent_gomp h hD b₀ B
  exact ⟨C, hC, _, fun x y hx hxy hy => ceiling_is (d := fun m => inShape (gTwo rows) (m, t m)) hf hC hx hxy hy⟩

end Surpyval.SolvedGompertzCeiling

#print axioms Surpyval.SolvedGompertzCeiling.gTwo_smooth
#print axioms Surpyval.SolvedGompertzCeiling.one_rate
#print axioms Surpyval.SolvedGompertzCeiling.rate_between_line
#print axioms Surpyval.SolvedGompertzCeiling.gHighest_lub
#print axioms Surpyval.SolvedGompertzCeiling.near_tangent_gomp
#print axioms Surpyval.SolvedGompertzCeiling.piece_ceiling_gomp
