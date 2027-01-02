import SurpyvalProofs.CeilingEnds
import SurpyvalProofs.OneCurveBelow
import SurpyvalProofs.ExistencePH

/-!
# Failures that are rare without limit

Rows of any kind in any windows, at one held shape `b`, as a function of the rate `lam = alpha ^ (-b)`. As the rate goes to 0 failures become
rare, and a unit that is known of only because it failed by some age keeps its likelihood. So the likelihood can be highest in that limit, where
there is no Weibull. `rate_attained` says when it is not: if some unit in a window without an end failed, or if the *middles* add up to more than 0
(`middles`): the middles of the windows, on the scale `x ^ b`, less those of what is known.

It is the part of Theorem 17 of `docs/proofs/truncated_regressions.rst` that is about one group.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## A row at a small rate -/

/-- `(1 - exp (-x)) / x`, and 1 at `x = 0` -/
noncomputable def shareFn : ℝ → ℝ := dslope (fun x => -exp (-x)) 0

lemma shareFn_ne {x : ℝ} (hx : x ≠ 0) : shareFn x = (1 - exp (-x)) / x := by
  unfold shareFn
  rw [dslope_of_ne _ hx, slope_def_field]
  simp only [neg_zero, exp_zero, sub_zero]; ring

lemma hasDeriv_negExp (x : ℝ) : HasDerivAt (fun x => -exp (-x)) (exp (-x)) x := by
  exact ((hasDerivAt_neg x).exp.neg).congr_deriv (by ring)

lemma shareFn_zero : shareFn 0 = 1 := by
  unfold shareFn
  rw [dslope_same, (hasDeriv_negExp 0).deriv]; simp

lemma shareFn_pos {x : ℝ} (hx : 0 ≤ x) : 0 < shareFn x := by
  rcases hx.eq_or_lt with rfl | hx
  · rw [shareFn_zero]; exact one_pos
  · rw [shareFn_ne hx.ne']; exact div_pos (fail_pos hx) hx

lemma continuous_shareFn : Continuous shareFn := by
  refine continuous_iff_continuousAt.mpr fun x => ?_
  by_cases hx : x = 0
  · subst hx
    exact continuousAt_dslope_same.mpr (hasDeriv_negExp 0).differentiableAt
  · exact (continuousAt_dslope_of_ne hx).mpr (hasDeriv_negExp x).continuousAt

/-- The weight of the row if its unit failed and its window has no end, and 0 if not. -/
noncomputable def Row.freeWeight (row : Row) : ℝ :=
  row.n * (row.exact + onEnd (fun _ => 1) row.goneBy - onEnd (fun _ => 1) row.r)

/-- What the row adds less `freeWeight * log lam`; it has a value at the rate 0 too. -/
noncomputable def Row.smooth (row : Row) (b lam : ℝ) : ℝ :=
  row.n * (row.exact * log (b * row.aliveAt ^ b / row.aliveAt) - (row.aliveAt ^ b - row.l ^ b) * lam +
    onEnd (fun q => log (q ^ b - row.aliveAt ^ b) + log (shareFn ((q ^ b - row.aliveAt ^ b) * lam))) row.goneBy -
    onEnd (fun r => log (r ^ b - row.l ^ b) + log (shareFn ((r ^ b - row.l ^ b) * lam))) row.r)

lemma logMass_split {b lam : ℝ} (hlam : 0 < lam) {p : ℝ} (hp : 0 ≤ p) (hb : 0 < b) {q : WithTop ℝ} (hpq : (p : WithTop ℝ) < q) :
    logMass (gap b p q) lam = onEnd (fun _ => 1) q * log lam +
      onEnd (fun q => log (q ^ b - p ^ b) + log (shareFn ((q ^ b - p ^ b) * lam))) q := by
  induction q with
  | top => simp [gap, logMass, onEnd]
  | coe q =>
    have hg := power_gap hp (WithTop.coe_lt_coe.mp hpq) hb
    show log (1 - exp (-((q ^ b - p ^ b) * lam))) = 1 * log lam + (log (q ^ b - p ^ b) + log (shareFn ((q ^ b - p ^ b) * lam)))
    rw [shareFn_ne (mul_pos hg hlam).ne', log_div (fail_pos (mul_pos hg hlam)).ne' (mul_pos hg hlam).ne', log_mul hg.ne' hlam.ne']
    ring

/-- **The row in two parts.** -/
lemma Row.split {row : Row} (h : row.Legal) {b lam : ℝ} (hb : 0 < b) (hlam : 0 < lam) :
    row.logLik (scaleAt b lam) b = row.freeWeight * log lam + row.smooth b lam := by
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  obtain ⟨seen, l, r, n⟩ := row
  have ranges : ∀ (a : ℝ) (q : WithTop ℝ), l ≤ a → (a : WithTop ℝ) < q → (l : WithTop ℝ) < r →
      log (between (scaleAt b lam) b a q) - log (between (scaleAt b lam) b l r) =
        (0 + onEnd (fun _ => 1) q - onEnd (fun _ => 1) r) * log lam + (0 * log (b * a ^ b / a) - (a ^ b - l ^ b) * lam +
        onEnd (fun q => log (q ^ b - a ^ b) + log (shareFn ((q ^ b - a ^ b) * lam))) q -
        onEnd (fun r => log (r ^ b - l ^ b) + log (shareFn ((r ^ b - l ^ b) * lam))) r) := by
    intro a q ha haq hlr
    rw [log_between_scaleAt hb hlam (hl.trans ha) haq, log_between_scaleAt hb hlam hl hlr,
      logMass_split hlam (hl.trans ha) hb haq, logMass_split hlam hl hb hlr]
    ring
  unfold Row.logLik Row.freeWeight Row.smooth
  rw [mul_assoc, ← mul_add]
  congr 1
  cases seen with
  | failedAt x =>
    have hx : 0 < x := lt_of_le_of_lt hl h.2.2.1
    show log (dens (scaleAt b lam) b x) - log (between (scaleAt b lam) b l r) = _
    rw [log_dens_scaleAt hb hlam hx, log_between_scaleAt hb hlam hl hlr, logMass_split hlam hl hb hlr]
    simp only [Row.exact, Row.aliveAt, Row.goneBy, onEnd]
    ring
  | running x => exact ranges x r hls hstop hlr
  | failedBy x => exact ranges l x le_rfl hstop hlr
  | failedBetween a c => exact ranges a c hls hstop hlr

lemma Row.freeWeight_nonneg {row : Row} (h : row.Legal) : 0 ≤ row.freeWeight :=
  mul_nonneg h.1.le (Row.alone_nonneg h)

/-- It is above 0 exactly if the unit failed and its window has no end. -/
lemma Row.freeWeight_pos {row : Row} (h : row.Legal) : (row.EndsOpen → row.freeWeight = row.n) ∧ (¬row.EndsOpen → row.freeWeight = 0) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  unfold Row.EndsOpen Row.EndsInside Row.freeWeight
  induction r with
  | top =>
    cases seen with
    | failedAt x => simp [Row.exact, Row.goneBy, onEnd]
    | running x => simp [Row.exact, Row.goneBy, onEnd]
    | failedBy x => simp [Row.exact, Row.goneBy, onEnd]
    | failedBetween a c => simp [Row.exact, Row.goneBy, onEnd]
  | coe r =>
    refine ⟨fun hr => absurd hr.2 (WithTop.coe_ne_top), fun _ => ?_⟩
    cases seen with
    | failedAt x => simp [Row.exact, Row.goneBy, onEnd]
    | running x => simp [Row.exact, Row.goneBy, onEnd]
    | failedBy x => simp [Row.exact, Row.goneBy, onEnd]
    | failedBetween a c => simp [Row.exact, Row.goneBy, onEnd]

/-- Both parts are continuous in the shape and the rate, the second down to the rate 0. -/
lemma Row.continuousOn_smooth {row : Row} (h : row.Legal) :
    ContinuousOn (fun q : ℝ × ℝ => row.smooth q.1 q.2) (Ioi 0 ×ˢ Ici 0) := by
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  have pow : ∀ x : ℝ, 0 ≤ x → ContinuousOn (fun q : ℝ × ℝ => x ^ q.1) (Ioi 0 ×ˢ Ici 0) := fun x hx q hq =>
    (ContinuousAt.comp (f := fun q : ℝ × ℝ => q.1) (g := fun b : ℝ => x ^ b) (x := q)
      (hasDeriv_power hx hq.1).continuousAt continuousAt_fst).continuousWithinAt
  have snd : ContinuousOn (fun q : ℝ × ℝ => q.2) (Ioi 0 ×ˢ Ici 0) := continuousOn_snd
  have part : ∀ (p : ℝ) (q : WithTop ℝ), 0 ≤ p → (p : WithTop ℝ) < q → ContinuousOn (fun e : ℝ × ℝ =>
      onEnd (fun q => log (q ^ e.1 - p ^ e.1) + log (shareFn ((q ^ e.1 - p ^ e.1) * e.2))) q) (Ioi 0 ×ˢ Ici 0) := by
    intro p q hp hpq
    induction q with
    | top => exact continuousOn_const
    | coe q =>
      have hpq := WithTop.coe_lt_coe.mp hpq
      have hg := (pow q (hp.trans hpq.le)).sub (pow p hp)
      refine (hg.log fun e he => (power_gap hp hpq he.1).ne').add
        ((continuous_shareFn.comp_continuousOn (hg.mul snd)).log fun e he => ?_)
      exact (shareFn_pos (mul_nonneg (power_gap hp hpq he.1).le he.2)).ne'
  have ex : ContinuousOn (fun q : ℝ × ℝ => row.exact * log (q.1 * row.aliveAt ^ q.1 / row.aliveAt)) (Ioi 0 ×ˢ Ici 0) := by
    rcases hkind with ⟨-, -, h1⟩ | ⟨h1, -⟩
    · have hs : 0 < row.aliveAt := lt_of_le_of_lt hl h1
      refine continuousOn_const.mul (((continuousOn_fst.mul (pow _ hs.le)).div_const _).log fun e he => ?_)
      exact (div_pos (mul_pos he.1 (rpow_pos_of_pos hs _)) hs).ne'
    · simp only [h1, zero_mul]; exact continuousOn_const
  exact continuousOn_const.mul (((ex.sub (((pow _ (hl.trans hls)).sub (pow _ hl)).mul snd)).add
    (part _ _ (hl.trans hls) hstop)).sub (part _ _ hl hlr))

/-! ## The slope at a small rate -/

/-- The middle of the window less the middle of what is known, on the scale `x ^ b`, times the weight. A unit still running
fails by the end of its window. A window without an end has no middle, and the hazard that its unit lived through counts. -/
noncomputable def Row.middles (row : Row) (b : ℝ) : ℝ :=
  match row.r, row.stop with
  | (r : ℝ), (e : ℝ) => row.n * ((r ^ b + row.l ^ b) / 2 - (e ^ b + row.start ^ b) / 2)
  | _, _ => -(row.n * (row.start ^ b - row.l ^ b))

/-- The slope of the row in the rate. -/
noncomputable def Row.rateSlopeAt (row : Row) (b lam : ℝ) : ℝ := row.inRate b (b * lam) / lam

lemma Row.hasDeriv_logLik {row : Row} (h : row.Legal) {b lam : ℝ} (hb : 0 < b) (hlam : 0 < lam) :
    HasDerivAt (fun lam => row.logLik (scaleAt b lam) b) (row.rateSlopeAt b lam) lam := by
  have h1 := (Row.hasDeriv_rate h hb hb hlam).1
  rw [mul_comm lam b] at h1
  refine h1.congr_of_eventuallyEq ?_
  filter_upwards [Ioi_mem_nhds hlam] with x hx
  have hx : 0 < x := hx
  rw [← Row.valueAt_eq h hb (mul_pos hx hb), mul_div_assoc, div_self hb.ne', mul_one]

lemma etaOf_coth {z : ℝ} (hz : 0 < z) : etaOf z = cothPart z - z / 2 := by linarith [restOf_eq hz]

lemma cothPart_small {w : ℝ} (hw : 0 < w) (hw1 : w ≤ 1) : cothPart w ≤ 1 + w ^ 2 := by
  have h1 := hump_le_sq hw hw1
  have h2 := cschPart_lt_one hw
  unfold hump at h1; linarith

/-- A row whose unit did not fail in a window without an end: its slope is at most `middles`, and close to that at a small rate. -/
lemma Row.slope_near {row : Row} (h : row.Legal) (ho : ¬row.EndsOpen) {b : ℝ} (hb : 0 < b) :
    (∀ lam, 0 < lam → row.rateSlopeAt b lam ≤ row.middles b) ∧
      ∃ D, 0 ≤ D ∧ ∀ lam, 0 < lam → D * lam ≤ 1 → row.middles b - row.n * (D ^ 2 * lam) ≤ row.rateSlopeAt b lam := by
  have hl := (Row.parts h).2.1
  have hn : 0 < row.n := h.1
  -- one formula for the three kinds in a window that ends: `e` is 1 for a known age, or the part of a range
  have key : ∀ (A C e m : ℝ) (E : ℝ → ℝ), 0 < C → (∀ lam, 0 < lam → 1 ≤ E lam ∧ E lam ≤ cothPart (C * lam)) → m = C / 2 - e →
      (∀ lam, 0 < lam → row.rateSlopeAt b lam = row.n * ((E lam - cothPart (C * lam)) / lam + m)) → row.middles b = row.n * m →
      (∀ lam, 0 < lam → row.rateSlopeAt b lam ≤ row.middles b) ∧
      ∃ D, 0 ≤ D ∧ ∀ lam, 0 < lam → D * lam ≤ 1 → row.middles b - row.n * (D ^ 2 * lam) ≤ row.rateSlopeAt b lam := by
    intro A C e m E hC hE _ hs hm
    refine ⟨fun lam hlam => ?_, C, hC.le, fun lam hlam hsm => ?_⟩
    · rw [hs lam hlam, hm]
      refine mul_le_mul_of_nonneg_left ?_ hn.le
      have := div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (hE lam hlam).2) hlam.le
      linarith
    · rw [hs lam hlam, hm, ← mul_sub]
      refine mul_le_mul_of_nonneg_left ?_ hn.le
      have h1 := cothPart_small (mul_pos hC hlam) hsm
      have h2 : -(C ^ 2 * lam) ≤ (E lam - cothPart (C * lam)) / lam := by
        rw [le_div_iff₀ hlam]; nlinarith [(hE lam hlam).1]
      linarith
  have z : ∀ x y lam : ℝ, b * lam * hazSize x y b = (y ^ b - x ^ b) * lam := fun x y lam => by
    unfold hazSize; field_simp
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, -, h⟩ := h
  simp only at hl hn key
  induction r with
  | top =>
    cases seen with
    | running x =>
      have e : ∀ lam, 0 < lam → Row.rateSlopeAt ⟨.running x, l, ⊤, n⟩ b lam = Row.middles ⟨.running x, l, ⊤, n⟩ b := by
        intro lam hlam
        simp only [Row.rateSlopeAt, Row.inRate, Row.exact, Row.aliveAt, Row.goneBy, onEnd, z, Row.middles, Row.start]
        field_simp; ring
      exact ⟨fun lam hlam => (e lam hlam).le, 0, le_rfl, fun lam hlam _ => by rw [e lam hlam]; simp⟩
    | failedAt x => exact absurd ⟨WithTop.coe_lt_top x, rfl⟩ ho
    | failedBy x => exact absurd ⟨WithTop.coe_lt_top x, rfl⟩ ho
    | failedBetween a c => exact absurd ⟨WithTop.coe_lt_top c, rfl⟩ ho
  | coe r =>
    have range : ∀ (seen : Seen) (a q : ℝ), l ≤ a → a < q → q ≤ r → Row.exact ⟨seen, l, r, n⟩ = 0 → Row.aliveAt ⟨seen, l, r, n⟩ = a →
        Row.goneBy ⟨seen, l, r, n⟩ = q → Row.middles ⟨seen, l, r, n⟩ b = n * ((r ^ b + l ^ b) / 2 - (q ^ b + a ^ b) / 2) →
        ∀ lam, 0 < lam → Row.rateSlopeAt ⟨seen, l, r, n⟩ b lam = n * ((cothPart ((q ^ b - a ^ b) * lam) -
          cothPart ((r ^ b - l ^ b) * lam)) / lam + ((r ^ b + l ^ b) / 2 - (q ^ b + a ^ b) / 2)) := by
      intro seen a q h1 h2 h3 e1 e2 e3 _ lam hlam
      have p1 := mul_pos (power_gap (hl.trans h1) h2 hb) hlam
      have p2 := mul_pos (power_gap hl (lt_of_le_of_lt h1 (h2.trans_le h3)) hb) hlam
      simp only [Row.rateSlopeAt, Row.inRate, e1, e2, e3, onEnd, z]
      rw [etaOf_coth p1, etaOf_coth p2]
      field_simp; ring
    have use : ∀ (seen : Seen) (a q : ℝ), l ≤ a → a < q → q ≤ r → Row.exact ⟨seen, l, r, n⟩ = 0 → Row.aliveAt ⟨seen, l, r, n⟩ = a →
        Row.goneBy ⟨seen, l, r, n⟩ = q → Row.middles ⟨seen, l, r, n⟩ b = n * ((r ^ b + l ^ b) / 2 - (q ^ b + a ^ b) / 2) →
        (∀ lam, 0 < lam → Row.rateSlopeAt ⟨seen, l, r, n⟩ b lam ≤ Row.middles ⟨seen, l, r, n⟩ b) ∧
        ∃ D, 0 ≤ D ∧ ∀ lam, 0 < lam → D * lam ≤ 1 →
          Row.middles ⟨seen, l, r, n⟩ b - n * (D ^ 2 * lam) ≤ Row.rateSlopeAt ⟨seen, l, r, n⟩ b lam := by
      intro seen a q h1 h2 h3 e1 e2 e3 e4
      have p2 := power_gap hl (lt_of_le_of_lt h1 (h2.trans_le h3)) hb
      have p1 := power_gap (hl.trans h1) h2 hb
      have hs := range seen a q h1 h2 h3 e1 e2 e3 e4
      have hle : q ^ b - a ^ b ≤ r ^ b - l ^ b := by
        have := rpow_le_rpow hl h1 hb.le
        have := rpow_le_rpow (hl.trans (h1.trans h2.le)) h3 hb.le
        linarith
      have bounds : ∀ lam, 0 < lam → 1 ≤ cothPart ((q ^ b - a ^ b) * lam) ∧
          cothPart ((q ^ b - a ^ b) * lam) ≤ cothPart ((r ^ b - l ^ b) * lam) := by
        intro lam hlam
        refine ⟨(one_lt_cothPart (mul_pos p1 hlam)).le, ?_⟩
        rcases hle.eq_or_lt with he | hlt
        · rw [he]
        · exact (cothPart_lt (mul_pos p1 hlam) (mul_lt_mul_of_pos_right hlt hlam)).le
      refine ⟨fun lam hlam => ?_, r ^ b - l ^ b, p2.le, fun lam hlam hsm => ?_⟩
      · rw [hs lam hlam, e4]
        refine mul_le_mul_of_nonneg_left ?_ hn.le
        have := div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (bounds lam hlam).2) hlam.le
        linarith
      · rw [hs lam hlam, e4, ← mul_sub]
        refine mul_le_mul_of_nonneg_left ?_ hn.le
        have h1 := cothPart_small (mul_pos p2 hlam) hsm
        have h2 : -((r ^ b - l ^ b) ^ 2 * lam) ≤ (cothPart ((q ^ b - a ^ b) * lam) - cothPart ((r ^ b - l ^ b) * lam)) / lam := by
          rw [le_div_iff₀ hlam]; nlinarith [(bounds lam hlam).1]
        linarith
    cases seen with
    | failedAt x =>
      have hx : l < x := h.1
      have hxr : x ≤ r := WithTop.coe_le_coe.mp h.2
      have p2 := power_gap hl (hx.trans_le hxr) hb
      have e4 : Row.middles ⟨.failedAt x, l, r, n⟩ b = n * ((r ^ b + l ^ b) / 2 - (x ^ b + x ^ b) / 2) := rfl
      have hs : ∀ lam, 0 < lam → Row.rateSlopeAt ⟨.failedAt x, l, r, n⟩ b lam =
          n * ((1 - cothPart ((r ^ b - l ^ b) * lam)) / lam + ((r ^ b + l ^ b) / 2 - (x ^ b + x ^ b) / 2)) := by
        intro lam hlam
        simp only [Row.rateSlopeAt, Row.inRate, Row.exact, Row.aliveAt, Row.goneBy, onEnd, z]
        rw [etaOf_coth (mul_pos p2 hlam)]
        field_simp; ring
      refine ⟨fun lam hlam => ?_, r ^ b - l ^ b, p2.le, fun lam hlam hsm => ?_⟩
      · rw [hs lam hlam, e4]
        refine mul_le_mul_of_nonneg_left ?_ hn.le
        have := div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (one_lt_cothPart (mul_pos p2 hlam)).le) hlam.le
        linarith
      · rw [hs lam hlam, e4, ← mul_sub]
        refine mul_le_mul_of_nonneg_left ?_ hn.le
        have h1 := cothPart_small (mul_pos p2 hlam) hsm
        have h2 : -((r ^ b - l ^ b) ^ 2 * lam) ≤ (1 - cothPart ((r ^ b - l ^ b) * lam)) / lam := by
          rw [le_div_iff₀ hlam]; nlinarith
        linarith
    | running x => exact use _ x r h.1 (WithTop.coe_lt_coe.mp h.2) le_rfl rfl rfl rfl rfl
    | failedBy x => exact use _ l x le_rfl h.1 (WithTop.coe_le_coe.mp h.2) rfl rfl rfl rfl
    | failedBetween a c => exact use _ a c h.1 h.2.1 (WithTop.coe_le_coe.mp h.2.2) rfl rfl rfl rfl

/-! ## All rows at one shape -/

/-- The sum of the `middles` of the rows. -/
noncomputable def middles (rows : List Row) (b : ℝ) : ℝ := sumRows rows fun row => row.middles b

/-- A unit alive at some age bounds the likelihood at a great rate. -/
lemma alive_bound {row : Row} (h : row.Legal) (hs : row.StartsInside) {b lam : ℝ} (hb : 0 < b) (hlam : 0 < lam)
    (h2 : 2 ≤ (row.aliveAt ^ b - row.l ^ b) * lam) : row.logLik (scaleAt b lam) b ≤
      row.most b b - row.n * ((row.aliveAt ^ b - row.l ^ b) * lam / 2 - 1 / 2) := by
  have ha := scaleAt_pos (beta := b) hlam
  obtain ⟨hn, hl, hls, -⟩ := Row.parts h
  have hlt : row.l < row.aliveAt := by
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x => exact hs
    | running x => exact hs
    | failedBy x => exact absurd hs id
    | failedBetween a c => exact hs
  have hstart : row.start = row.aliveAt := by
    obtain ⟨seen, l, r, n⟩ := row
    cases seen <;> rfl
  have cum : ∀ x, 0 ≤ x → cumAt (scaleAt b lam) b x = x ^ b * lam := fun x hx => power_scaleAt hb hlam hx
  have h3 := Row.late_most h ha hb le_rfl hstart hlt h2 (by
    rw [cum _ (hl.trans hls), cum _ hl, sub_mul])
  have h4 := half_exp (log ((row.aliveAt ^ b - row.l ^ b) * lam))
  rw [exp_log (by linarith)] at h4
  refine h3.trans ?_
  have := mul_le_mul_of_nonneg_left (show (row.aliveAt ^ b - row.l ^ b) * lam / 2 - 1 / 2 ≤
    (row.aliveAt ^ b - row.l ^ b) * lam - log ((row.aliveAt ^ b - row.l ^ b) * lam) - 46 / 100 by linarith) hn.le
  linarith

lemma alive_gap {row : Row} (h : row.Legal) (hs : row.StartsInside) {b : ℝ} (hb : 0 < b) : 0 < row.aliveAt ^ b - row.l ^ b := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => exact power_gap h.2.1 hs hb
  | running x => exact power_gap h.2.1 hs hb
  | failedBy x => exact absurd hs id
  | failedBetween a c => exact power_gap h.2.1 hs hb

/-- One of the sums is as high as it can be, if every other term is bounded. -/
lemma sumRows_one {rows : List Row} {F G : Row → ℝ} (h : ∀ row ∈ rows, F row ≤ G row) {row : Row} (hr : row ∈ rows) {A : ℝ}
    (hA : F row ≤ G row + A) : sumRows rows F ≤ sumRows rows G + A := sum_le_one h hr hA

section OneShape

variable {rows : List Row} {b : ℝ}

lemma rateLik_split (h : ∀ row ∈ rows, row.Legal) (hb : 0 < b) {lam : ℝ} (hlam : 0 < lam) :
    rateLik rows b lam = (sumRows rows Row.freeWeight) * log lam + sumRows rows fun row => row.smooth b lam := by
  rw [← sumRows_mul, ← sumRows_add]
  exact sumRows_congr fun row hr => Row.split (h row hr) hb hlam

lemma hasDeriv_rateLik (h : ∀ row ∈ rows, row.Legal) (hb : 0 < b) {lam : ℝ} (hlam : 0 < lam) :
    HasDerivAt (rateLik rows b) (sumRows rows fun row => row.rateSlopeAt b lam) lam :=
  hasDeriv_sumRows (F := fun row lam => row.logLik (scaleAt b lam) b) (F' := fun row lam => row.rateSlopeAt b lam)
    fun row hr => Row.hasDeriv_logLik (h row hr) hb hlam

/-- It does not rise for ever. -/
lemma rateLik_down (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.StartsInside) (hb : 0 < b) (K : ℝ) :
    ∃ R, 0 < R ∧ ∀ lam, R ≤ lam → rateLik rows b lam < K := by
  obtain ⟨row, hr, hs⟩ := hs
  have hn := (h row hr).1
  have hg := alive_gap (h row hr) hs hb
  -- the numbers alone
  have pick : ∀ g n M : ℝ, 0 < g → 0 < n → ∃ R, 0 < R ∧ ∀ lam, R ≤ lam → 2 ≤ g * lam ∧ M - n * (g * lam / 2 - 1 / 2) < K := by
    intro g n M hg hn
    refine ⟨(2 + 2 * (|M - K| + 1) / n) / g, by positivity, fun lam hlam => ?_⟩
    rw [div_le_iff₀ hg] at hlam
    have h0 : 0 ≤ 2 * (|M - K| + 1) / n := by positivity
    have h2 : n * (2 * (|M - K| + 1) / n) = 2 * (|M - K| + 1) := by field_simp
    have h3 := mul_le_mul_of_nonneg_left hlam hn.le
    have h4 := le_abs_self (M - K)
    have e : n * (lam * g) = n * (g * lam) := by ring
    exact ⟨by linarith, by linarith⟩
  obtain ⟨R, hR, hlow⟩ := pick _ _ (sumRows rows fun row => row.most b b) hg hn
  refine ⟨R, hR, fun lam hlam => lt_of_le_of_lt ?_ (hlow lam hlam).2⟩
  have hlam0 := hR.trans_le hlam
  have h1 := sumRows_one (rows := rows) (F := fun row => row.logLik (scaleAt b lam) b) (G := fun row => row.most b b)
    (fun r hr => Row.le_most (h r hr) (scaleAt_pos hlam0) hb le_rfl) hr
    (alive_bound (h row hr) hs hb hlam0 (hlow lam hlam).1)
  exact h1

lemma continuousOn_sumRows {X : Type*} [TopologicalSpace X] {rows : List Row} {F : Row → X → ℝ} {I : Set X}
    (h : ∀ row ∈ rows, ContinuousOn (F row) I) : ContinuousOn (fun x => sumRows rows fun row => F row x) I := by
  induction rows with
  | nil => simpa [sumRows] using continuousOn_const
  | cons r rs ih =>
    simp only [sumRows, List.map_cons, List.sum_cons]
    exact (h r List.mem_cons_self).add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))

lemma continuousOn_smooth_rate (h : ∀ row ∈ rows, row.Legal) (hb : 0 < b) :
    ContinuousOn (fun lam => sumRows rows fun row => row.smooth b lam) (Ici 0) := by
  refine continuousOn_sumRows (F := fun row lam => row.smooth b lam) fun row hr => ?_
  have h1 : ContinuousOn (fun lam : ℝ => (b, lam)) (Ici 0) := continuousOn_const.prodMk continuousOn_id
  exact ContinuousOn.comp (g := fun q : ℝ × ℝ => row.smooth q.1 q.2) (f := fun lam : ℝ => (b, lam))
    (Row.continuousOn_smooth (h row hr)) h1 fun x hx => ⟨hb, hx⟩

/-- Up to some rate every slope is close to its limit. -/
lemma slopes_near (h : ∀ row ∈ rows, row.Legal) (ho : ∀ row ∈ rows, ¬row.EndsOpen) (hb : 0 < b) {eps : ℝ} (he : 0 < eps) :
    ∃ d, 0 < d ∧ ∀ lam, 0 < lam → lam ≤ d → middles rows b - eps ≤ sumRows rows fun row => row.rateSlopeAt b lam := by
  unfold middles
  induction rows generalizing eps with
  | nil => exact ⟨1, one_pos, fun lam _ _ => by simp only [sumRows, List.map_nil, List.sum_nil]; linarith⟩
  | cons r rs ih =>
    obtain ⟨d, hd, h1⟩ := ih (fun r hr => h r (List.mem_cons_of_mem _ hr))
      (fun r hr => ho r (List.mem_cons_of_mem _ hr)) (eps := eps / 2) (by linarith)
    obtain ⟨-, D, hD, h2⟩ := Row.slope_near (h r List.mem_cons_self) (ho r List.mem_cons_self) hb
    have hn := (h r List.mem_cons_self).1
    refine ⟨min d (min (1 / (D + 1)) (eps / (2 * r.n * (D ^ 2 + 1)))), by positivity, fun lam hlam hle => ?_⟩
    have l1 := h1 lam hlam (hle.trans (min_le_left _ _))
    have l2 : lam ≤ 1 / (D + 1) := hle.trans ((min_le_right _ _).trans (min_le_left _ _))
    have l3 : lam ≤ eps / (2 * r.n * (D ^ 2 + 1)) := hle.trans ((min_le_right _ _).trans (min_le_right _ _))
    rw [le_div_iff₀ (by positivity)] at l2 l3
    have l4 := h2 lam hlam (by linarith)
    have l5 := mul_pos hn hlam
    simp only [sumRows, List.map_cons, List.sum_cons] at l1 ⊢
    have l6 : r.n * (D ^ 2 * lam) ≤ eps / 2 := by linarith
    linarith

/-- Near the rate 0 it is not higher than everywhere else. -/
lemma not_strictAnti (h : ∀ row ∈ rows, row.Legal) (hb : 0 < b) (hc : (∃ row ∈ rows, row.EndsOpen) ∨ 0 < middles rows b) :
    ¬StrictAntiOn (rateLik rows b) (Ioi 0) := by
  intro anti
  by_cases ho : ∃ row ∈ rows, row.EndsOpen
  · obtain ⟨row, hr, ho⟩ := ho
    have hw : 0 < sumRows rows Row.freeWeight := by
      have h1 := (Row.freeWeight_pos (h row hr)).1 ho
      have h2 := sumRows_one (rows := rows) (F := fun _ => 0) (G := Row.freeWeight)
        (fun r hr => Row.freeWeight_nonneg (h r hr)) hr (A := -row.n) (by rw [h1]; linarith)
      have h3 : (sumRows rows fun _ => (0:ℝ)) = 0 := by simp [sumRows]
      linarith [(h row hr).1]
    -- the second part is bounded near 0
    have hc := (continuousOn_smooth_rate h hb).mono (fun x (hx : x ∈ Icc (0:ℝ) 1) => hx.1)
    obtain ⟨c, hcI, hmax⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr zero_le_one) hc
    set M := sumRows rows fun row => row.smooth b c with hM
    set W := sumRows rows Row.freeWeight with hW
    set x := min (1 / 2) (exp ((rateLik rows b 1 - M) / W)) with hx
    have hx0 : 0 < x := lt_min (by norm_num) (exp_pos _)
    have hx1 : x < 1 := lt_of_le_of_lt (min_le_left _ _) (by norm_num)
    have h1 := anti (mem_Ioi.mpr hx0) (mem_Ioi.mpr one_pos) hx1
    rw [rateLik_split h hb hx0] at h1
    have h2 : (sumRows rows fun row => row.smooth b x) ≤ M := hmax ⟨hx0.le, hx1.le⟩
    have h3 := log_le_log hx0 (min_le_right (1 / 2) (exp ((rateLik rows b 1 - M) / W)))
    rw [log_exp, le_div_iff₀ hw] at h3
    linarith
  · have hG := hc.resolve_left ho
    have ho : ∀ row ∈ rows, ¬row.EndsOpen := fun row hr hrow => ho ⟨row, hr, hrow⟩
    obtain ⟨d, hd, hsl⟩ := slopes_near h ho hb (eps := middles rows b / 2) (by linarith)
    have mono : StrictMonoOn (rateLik rows b) (Icc (d / 2) d) := by
      refine strictMonoOn_of_deriv_pos (convex_Icc _ _)
        (fun x hx => (hasDeriv_rateLik h hb (by linarith [hx.1])).continuousAt.continuousWithinAt) fun x hx => ?_
      rw [interior_Icc] at hx
      rw [(hasDeriv_rateLik h hb (by linarith [hx.1])).deriv]
      linarith [hsl x (by linarith [hx.1]) hx.2.le]
    have m1 := mono ⟨le_rfl, by linarith⟩ ⟨by linarith, le_rfl⟩ (by linarith : d / 2 < d)
    have m2 := anti (mem_Ioi.mpr (by linarith : 0 < d / 2)) (mem_Ioi.mpr hd) (by linarith)
    linarith

/-- **One group at a held shape.** Some unit was alive at some age. If a unit in a window without an end failed, or the `middles` add up to more than 0,
some rate is best; if not, the likelihood is the higher the lower the rate. -/
theorem rate_attained (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.StartsInside) (hb : 0 < b) :
    (((∃ row ∈ rows, row.EndsOpen) ∨ 0 < middles rows b) → ∃ m, 0 < m ∧ ∀ lam, 0 < lam → rateLik rows b lam ≤ rateLik rows b m) ∧
      (¬((∃ row ∈ rows, row.EndsOpen) ∨ 0 < middles rows b) → StrictAntiOn (rateLik rows b) (Ioi 0)) := by
  have hsay : ∃ row ∈ rows, row.Says := by
    obtain ⟨row, hr, hs⟩ := hs
    exact ⟨row, hr, Row.says_of_inside (Or.inl hs)⟩
  have shape : RisesThenFalls (rateLik rows b) := rate_shape h hsay hb
  constructor
  · intro hc
    have notAnti := not_strictAnti h hb hc
    rcases shape with ⟨m, hm, up, down⟩ | up | down
    · refine ⟨m, hm, fun lam hlam => ?_⟩
      rcases le_total lam m with hle | hle
      · exact up.monotoneOn ⟨hlam, hle⟩ ⟨hm, le_rfl⟩ hle
      · exact down.antitoneOn (mem_Ici.mpr le_rfl) (mem_Ici.mpr hle) hle
    · exfalso
      obtain ⟨R, hR, hd⟩ := rateLik_down h hs hb (rateLik rows b 1)
      have h1 := hd (max R 2) (le_max_left _ _)
      have h2 := up (mem_Ioi.mpr one_pos) (mem_Ioi.mpr (hR.trans_le (le_max_left R 2))) (lt_of_lt_of_le (by norm_num) (le_max_right R 2))
      linarith
    · exact absurd down notAnti
  · intro hc
    rw [not_or] at hc
    have ho : ∀ row ∈ rows, ¬row.EndsOpen := fun row hr hrow => hc.1 ⟨row, hr, hrow⟩
    have anti : AntitoneOn (rateLik rows b) (Ioi 0) := by
      refine antitoneOn_of_deriv_nonpos (convex_Ioi 0)
        (fun x hx => (hasDeriv_rateLik h hb hx).continuousAt.continuousWithinAt)
        (fun x hx => (hasDeriv_rateLik h hb (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
      have hx : 0 < x := interior_subset hx
      rw [(hasDeriv_rateLik h hb hx).deriv]
      exact (sumRows_le fun row hr => (Row.slope_near (h row hr) (ho row hr) hb).1 x hx).trans (not_lt.mp hc.2)
    rcases shape with ⟨m, hm, up, down⟩ | up | down
    · exfalso
      have h1 := up ⟨half_pos hm, by linarith⟩ ⟨hm, le_rfl⟩ (half_lt_self hm)
      have h2 := anti (mem_Ioi.mpr (half_pos hm)) (mem_Ioi.mpr hm) (half_lt_self hm).le
      linarith
    · exfalso
      have h1 := up (mem_Ioi.mpr one_pos) (mem_Ioi.mpr two_pos) one_lt_two
      have h2 := anti (mem_Ioi.mpr one_pos) (mem_Ioi.mpr two_pos) one_lt_two.le
      linarith
    · exact down

end OneShape

end Surpyval

#print axioms Surpyval.rate_attained
