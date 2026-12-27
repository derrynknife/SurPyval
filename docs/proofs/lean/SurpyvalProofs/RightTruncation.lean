import SurpyvalProofs.OneCurveBelow
import SurpyvalProofs.LateEntryAny

/-!
# One row as its failures become rare

At a held shape, as the rate goes to 0: a row that is no failure in a window without an end has a slope that tends to `Row.lag`, by how much the
middle of its window is later than the middle of what is known, on the scale `age ^ shape` (`row_starts`). A failure in a window without an end becomes
ever less likely (`row_open_low`). As the rate grows no row gains without limit, and one known to have been alive at some age loses
(`row_high`). These are the steps on one row for Theorem 17 of `docs/proofs/truncated_regressions.rst`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

variable {p : ℕ}

/-! ## The middles -/

/-- By how much the middle of the window is later than the middle of what is known, on the scale `x ^ b`, times the number of units. A window without an
end has no middle: there a unit still running counts with the time it lived through, with a minus. -/
noncomputable def Row.lag (row : Row) (b : ℝ) : ℝ :=
  match row.r, row.stop with
  | (r : ℝ), (q : ℝ) => row.n * ((r ^ b + row.l ^ b) / 2 - (q ^ b + row.start ^ b) / 2)
  | _, _ => -(row.n * (row.start ^ b - row.l ^ b))

/-- The same for a list of rows. -/
noncomputable def lagOf (rows : List Row) (b : ℝ) : ℝ := (rows.map fun row => row.lag b).sum

/-! ## Two kinds of functions of the rate -/

/-- a failure at a known age, `A` after the start of a window of the length `D` -/
noncomputable def exactAt (K A : ℝ) (D : WithTop ℝ) (x : ℝ) : ℝ := log x + K - A * x - logMass D x

/-- a range of the length `B` that starts `A` after the start of a window of the length `D` -/
noncomputable def rangeAt (A : ℝ) (B D : WithTop ℝ) (x : ℝ) : ℝ := -(A * x) + logMass B x - logMass D x

lemma rate_limit {d : ℝ} (hd : 0 < d) :
    Tendsto (fun x => x⁻¹ - rateSlope d x) (𝓝[>] 0) (𝓝 (d / 2)) := by
  -- it is `d / 2` but for `(w coth w - 1) / x`, which lies between 0 and a slope of `cosh` at 0
  have h1 : HasDerivAt (fun x : ℝ => cosh (d * x / 2)) 0 0 := by
    have : HasDerivAt (fun x : ℝ => d * x / 2) (d / 2) 0 := by
      simpa using ((hasDerivAt_id (0:ℝ)).const_mul d).div_const 2
    simpa using this.cosh
  have h2 := (hasDerivWithinAt_iff_tendsto_slope' (fun h => lt_irrefl (0:ℝ) h)).mp (h1.hasDerivWithinAt (s := Ioi 0))
  have h3 : Tendsto (fun x => d / 2 - slope (fun x : ℝ => cosh (d * x / 2)) 0 x) (𝓝[>] 0) (𝓝 (d / 2)) := by
    simpa using tendsto_const_nhds.sub h2
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' h3 tendsto_const_nhds ?_ ?_
  · filter_upwards [self_mem_nhdsWithin] with x hx
    have hx : 0 < x := hx
    have hw : 0 < d * x / 2 := by positivity
    have hs := sinh_pos_iff.mpr hw
    have e := rateSlope_eq hd hx
    have k : cothPart (d * x) ≤ cosh (d * x / 2) := by
      unfold cothPart
      rw [div_le_iff₀ hs]
      have := self_lt_sinh_iff.mpr hw
      nlinarith [cosh_pos (d * x / 2)]
    rw [slope_def_field, sub_zero, mul_zero, zero_div, cosh_zero, ← mul_le_mul_iff_left₀ hx]
    have e2 : (x⁻¹ - rateSlope d x) * x = 1 - rateSlope d x * x := by field_simp
    have e3 : (d / 2 - (cosh (d * x / 2) - 1) / x) * x = d * x / 2 - (cosh (d * x / 2) - 1) := by field_simp
    rw [e2, e3, e]; linarith
  · filter_upwards [self_mem_nhdsWithin] with x hx
    have hx : 0 < x := hx
    have e := rateSlope_eq hd hx
    have k := one_lt_cothPart (mul_pos hd hx)
    rw [← mul_le_mul_iff_left₀ hx]
    have e2 : (x⁻¹ - rateSlope d x) * x = 1 - rateSlope d x * x := by field_simp
    rw [e2, e]; linarith

/-- `f` has a slope at every rate, which tends to `g` as the rate goes to 0. -/
def StartsWith (g : ℝ) (f : ℝ → ℝ) : Prop :=
  ∃ f' : ℝ → ℝ, (∀ x, 0 < x → HasDerivAt f (f' x) x) ∧ Tendsto f' (𝓝[>] 0) (𝓝 g)

lemma StartsWith.add {g h : ℝ} {f k : ℝ → ℝ} (hf : StartsWith g f) (hk : StartsWith h k) :
    StartsWith (g + h) (fun x => f x + k x) := by
  obtain ⟨f', a1, a2⟩ := hf
  obtain ⟨k', b1, b2⟩ := hk
  exact ⟨fun x => f' x + k' x, fun x hx => (a1 x hx).add (b1 x hx), a2.add b2⟩

lemma StartsWith.const_mul {g n : ℝ} {f : ℝ → ℝ} (hf : StartsWith g f) :
    StartsWith (n * g) (fun x => n * f x) := by
  obtain ⟨f', a1, a2⟩ := hf
  exact ⟨fun x => n * f' x, fun x hx => (a1 x hx).const_mul n, a2.const_mul n⟩

lemma StartsWith.congr {g : ℝ} {f k : ℝ → ℝ} (hf : StartsWith g f) (h : ∀ x, 0 < x → k x = f x) :
    StartsWith g k := by
  obtain ⟨f', a1, a2⟩ := hf
  refine ⟨f', fun x hx => (a1 x hx).congr_of_eventuallyEq ?_, a2⟩
  filter_upwards [Ioi_mem_nhds hx] with t ht using h t ht

lemma starts_exact (K A : ℝ) {d : ℝ} (hd : 0 < d) : StartsWith (d / 2 - A) (exactAt K A (d : ℝ)) := by
  refine ⟨fun x => x⁻¹ - rateSlope d x - A, fun x hx => ?_, (rate_limit hd).sub_const A⟩
  have h1 : HasDerivAt (fun x : ℝ => A * x) A x := by simpa using (hasDerivAt_id x).const_mul A
  exact ((((hasDerivAt_log hx.ne').add_const K).sub h1).sub (hasDeriv_logMass hd hx)).congr_deriv (by ring)

lemma starts_range (A : ℝ) {β d : ℝ} (hβ : 0 < β) (hd : 0 < d) :
    StartsWith (d / 2 - β / 2 - A) (rangeAt A (β : ℝ) (d : ℝ)) := by
  refine ⟨fun x => (x⁻¹ - rateSlope d x) - (x⁻¹ - rateSlope β x) - A, fun x hx => ?_,
    ((rate_limit hd).sub (rate_limit hβ)).sub_const A⟩
  have h1 : HasDerivAt (fun x : ℝ => A * x) A x := by simpa using (hasDerivAt_id x).const_mul A
  exact ((h1.fun_neg.add (hasDeriv_logMass hβ hx)).sub (hasDeriv_logMass hd hx)).congr_deriv (by ring)

lemma starts_open (A : ℝ) : StartsWith (-A) (rangeAt A ⊤ ⊤) := by
  refine ⟨fun _ => -A, fun x _ => ?_, tendsto_const_nhds⟩
  have h1 : HasDerivAt (fun x : ℝ => A * x) A x := by simpa using (hasDerivAt_id x).const_mul A
  exact ((h1.fun_neg.add (hasDerivAt_const x (0:ℝ))).sub (hasDerivAt_const x (0:ℝ))).congr_deriv (by ring)

/-! ## The rows -/

lemma row_exactAt {x0 l n : ℝ} {r : WithTop ℝ} (h : Row.Legal ⟨.failedAt x0, l, r, n⟩) {b : ℝ} (hb : 0 < b)
    {x : ℝ} (hx : 0 < x) : Row.logLik (scaleAt b x) b ⟨.failedAt x0, l, r, n⟩ =
      n * exactAt (log (b * x0 ^ b / x0)) (x0 ^ b - l ^ b) (gap b l r) x := by
  obtain ⟨hn, hl, h⟩ := h
  have h1 : l < x0 := h.1
  have hl : 0 ≤ l := hl
  have hlr : (l : WithTop ℝ) < r := lt_of_lt_of_le (WithTop.coe_lt_coe.mpr h1) h.2
  simp only [Row.logLik, Row.seenChance, Row.windowChance, exactAt]
  rw [log_dens_scaleAt hb hx (lt_of_le_of_lt hl h1), log_between_scaleAt hb hx hl hlr]; ring

/-- for a row that is not a failure at a known age -/
def Row.IsRange (row : Row) : Prop := ∀ x, row.seen ≠ .failedAt x

lemma range_facts {row : Row} (h : row.Legal) (hi : row.IsRange) :
    0 ≤ row.start ∧ row.l ≤ row.start ∧ (row.start : WithTop ℝ) < row.stop ∧ row.stop ≤ row.r := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  cases seen with
  | failedAt x => exact absurd rfl (hi x)
  | running x => exact ⟨le_trans hl h.1, h.1, h.2, le_rfl⟩
  | failedBy x => exact ⟨hl, le_rfl, WithTop.coe_lt_coe.mpr h.1, h.2⟩
  | failedBetween u v => exact ⟨le_trans hl h.1, h.1, WithTop.coe_lt_coe.mpr h.2.1, h.2.2⟩

lemma row_rangeAt {row : Row} (h : row.Legal) (hi : row.IsRange) {b : ℝ} (hb : 0 < b) {x : ℝ} (hx : 0 < x) :
    row.logLik (scaleAt b x) b =
      row.n * rangeAt (row.start ^ b - row.l ^ b) (gap b row.start row.stop) (gap b row.l row.r) x := by
  obtain ⟨f1, f2, f3, f4⟩ := range_facts h hi
  have hl : 0 ≤ row.l := h.2.1
  have hlr : (row.l : WithTop ℝ) < row.r := lt_of_le_of_lt (WithTop.coe_le_coe.mpr f2) (lt_of_lt_of_le f3 f4)
  have e : row.seenChance (scaleAt b x) b = between (scaleAt b x) b row.start row.stop := by
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x => exact absurd rfl (hi x)
    | running x => rfl
    | failedBy x => rfl
    | failedBetween u v => rfl
  unfold Row.logLik Row.windowChance rangeAt
  rw [e, log_between_scaleAt hb hx f1 f3, log_between_scaleAt hb hx hl hlr]; ring

lemma starts_inside_iff {row : Row} (h : row.Legal) {b : ℝ} (hb : 0 < b) :
    0 ≤ row.start ^ b - row.l ^ b ∧ (row.StartsInside → 0 < row.start ^ b - row.l ^ b) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  have hl : 0 ≤ l := hl
  have mono : ∀ {a : ℝ}, l ≤ a → 0 ≤ a ^ b - l ^ b := fun ha => sub_nonneg.mpr (rpow_le_rpow hl ha hb.le)
  have strict : ∀ {a : ℝ}, l < a → 0 < a ^ b - l ^ b := fun ha => sub_pos.mpr (rpow_lt_rpow hl ha hb)
  cases seen with
  | failedAt x => exact ⟨mono h.1.le, fun h' => strict h'⟩
  | running x => exact ⟨mono h.1, fun h' => strict h'⟩
  | failedBy x => exact ⟨mono le_rfl, fun h' => absurd h' id⟩
  | failedBetween u v => exact ⟨mono h.1, fun h' => strict h'⟩

/-- As the rate goes to 0: the slope of a row that is no failure in a window without an end tends to its lag. -/
lemma row_starts {row : Row} (h : row.Legal) {b : ℝ} (hb : 0 < b) (ho : ¬row.EndsOpen) :
    StartsWith (row.lag b) (fun x => row.logLik (scaleAt b x) b) := by
  have hl : 0 ≤ row.l := h.2.1
  by_cases hi : row.IsRange
  · obtain ⟨f1, f2, f3, f4⟩ := range_facts h hi
    have form : ∀ x, 0 < x → row.logLik (scaleAt b x) b =
      row.n * rangeAt (row.start ^ b - row.l ^ b) (gap b row.start row.stop) (gap b row.l row.r) x :=
        fun x hx => row_rangeAt h hi hb hx
    have hopen : row.r = ⊤ → row.stop = ⊤ := by
      intro hr
      by_contra hq
      apply ho
      refine ⟨?_, hr⟩
      obtain ⟨seen, l, r, n⟩ := row
      have hr : r = ⊤ := hr
      subst hr
      cases seen with
      | failedAt x => exact WithTop.coe_lt_top x
      | running x => exact absurd rfl hq
      | failedBy x => exact WithTop.coe_lt_top x
      | failedBetween u v => exact WithTop.coe_lt_top v
    unfold Row.lag
    generalize row.start = a at *
    generalize row.stop = q at *
    generalize row.r = r at *
    induction r with
    | top =>
      have hq := hopen rfl
      subst hq
      have := (starts_open (a ^ b - row.l ^ b)).const_mul (n := row.n)
      rw [mul_neg] at this
      exact this.congr form
    | coe r =>
      induction q with
      | top => exact absurd f4 (not_le.mpr (WithTop.coe_lt_top r))
      | coe q =>
        have g1 : a < q := WithTop.coe_lt_coe.mp f3
        have g2 : q ≤ r := WithTop.coe_le_coe.mp f4
        have hβ : 0 < q ^ b - a ^ b := sub_pos.mpr (rpow_lt_rpow f1 g1 hb)
        have hd : 0 < r ^ b - row.l ^ b := sub_pos.mpr (rpow_lt_rpow hl (by linarith) hb)
        have k := ((starts_range (a ^ b - row.l ^ b) hβ hd).const_mul (n := row.n)).congr form
        have e : row.n * ((r ^ b - row.l ^ b) / 2 - (q ^ b - a ^ b) / 2 - (a ^ b - row.l ^ b)) =
            row.n * ((r ^ b + row.l ^ b) / 2 - (q ^ b + a ^ b) / 2) := by ring
        rw [e] at k
        exact k
  · unfold Row.IsRange at hi
    push Not at hi
    obtain ⟨x0, hx0⟩ := hi
    obtain ⟨seen, l, r, n⟩ := row
    have hx0 : seen = .failedAt x0 := hx0
    subst hx0
    have h1 : l < x0 := h.2.2.1
    have h2 : (x0 : WithTop ℝ) ≤ r := h.2.2.2
    induction r with
    | top => exact absurd ⟨WithTop.coe_lt_top x0, rfl⟩ ho
    | coe r =>
      have g2 : x0 ≤ r := WithTop.coe_le_coe.mp h2
      have hd : 0 < r ^ b - l ^ b := sub_pos.mpr (rpow_lt_rpow hl (by linarith) hb)
      have k := ((starts_exact (log (b * x0 ^ b / x0)) (x0 ^ b - l ^ b) hd).const_mul (n := n)).congr
        fun x hx => row_exactAt h hb hx
      have e : n * ((r ^ b - l ^ b) / 2 - (x0 ^ b - l ^ b)) =
          n * ((r ^ b + l ^ b) / 2 - (x0 ^ b + x0 ^ b) / 2) := by ring
      rw [e] at k
      exact k

/-- As the rate goes to 0: a failure in a window without an end becomes ever less likely. -/
lemma row_open_low {row : Row} (h : row.Legal) {b : ℝ} (hb : 0 < b) (ho : row.EndsOpen) :
    ∃ C, ∀ x, 0 < x → x ≤ 1 → row.logLik (scaleAt b x) b ≤ C + row.n * log x := by
  have hn : 0 < row.n := h.1
  have hA := (starts_inside_iff h hb).1
  obtain ⟨he, hr⟩ := ho
  by_cases hi : row.IsRange
  · obtain ⟨f1, f2, f3, f4⟩ := range_facts h hi
    have form : ∀ x, 0 < x → row.logLik (scaleAt b x) b =
      row.n * rangeAt (row.start ^ b - row.l ^ b) (gap b row.start row.stop) (gap b row.l row.r) x :=
        fun x hx => row_rangeAt h hi hb hx
    rw [hr] at form
    have hq : row.stop ≠ ⊤ := by
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | failedAt x => exact absurd rfl (hi x)
      | running x => exact absurd he id
      | failedBy x => exact WithTop.coe_ne_top
      | failedBetween u v => exact WithTop.coe_ne_top
    generalize row.stop = q at *
    induction q with
    | top => exact absurd rfl hq
    | coe q =>
      have hβ : 0 < q ^ b - row.start ^ b := sub_pos.mpr (rpow_lt_rpow f1 (WithTop.coe_lt_coe.mp f3) hb)
      refine ⟨row.n * log (q ^ b - row.start ^ b), fun x hx _ => ?_⟩
      rw [form x hx, ← mul_add]
      refine mul_le_mul_of_nonneg_left ?_ hn.le
      have k := logMass_le_log hβ hx
      have k2 := mul_nonneg hA hx.le
      have e : logMass (gap b row.l ⊤) x = 0 := rfl
      have e2 : gap b row.start (q : WithTop ℝ) = ((q ^ b - row.start ^ b : ℝ) : WithTop ℝ) := rfl
      unfold rangeAt
      rw [e, e2]; linarith
  · unfold Row.IsRange at hi
    push Not at hi
    obtain ⟨x0, hx0⟩ := hi
    obtain ⟨seen, l, r, n⟩ := row
    have hx0 : seen = .failedAt x0 := hx0
    subst hx0
    have hr : r = ⊤ := hr
    subst hr
    refine ⟨n * log (b * x0 ^ b / x0), fun x hx _ => ?_⟩
    rw [row_exactAt h hb hx, ← mul_add]
    refine mul_le_mul_of_nonneg_left ?_ hn.le
    have e : logMass (gap b l ⊤) x = 0 := rfl
    have hA : 0 ≤ x0 ^ b - l ^ b := hA
    unfold exactAt
    rw [e]; linarith [mul_nonneg hA hx.le]

/-- As the rate grows: no row gains without limit, and one known to be alive at some age loses. -/
lemma row_high {row : Row} (h : row.Legal) {b : ℝ} (hb : 0 < b) :
    ∃ C c, 0 ≤ c ∧ (row.StartsInside → 0 < c) ∧ ∀ x, 1 ≤ x → row.logLik (scaleAt b x) b ≤ C - c * x := by
  have hn : 0 < row.n := h.1
  have hl : 0 ≤ row.l := h.2.1
  obtain ⟨hA, hA'⟩ := starts_inside_iff h hb
  by_cases hi : row.IsRange
  · obtain ⟨f1, f2, f3, f4⟩ := range_facts h hi
    refine ⟨0, row.n * (row.start ^ b - row.l ^ b), mul_nonneg hn.le hA, fun hs => mul_pos hn (hA' hs),
      fun x hx => ?_⟩
    have hx0 : 0 < x := by linarith
    rw [row_rangeAt h hi hb hx0, zero_sub, mul_assoc, ← mul_neg]
    refine mul_le_mul_of_nonneg_left ?_ hn.le
    have k : logMass (gap b row.start row.stop) x ≤ logMass (gap b row.l row.r) x := by
      generalize row.stop = q at *
      generalize row.r = r at *
      induction r with
      | top => exact logMass_nonpos (gap_pos hb f1 f3) hx0
      | coe r =>
        induction q with
        | top => exact absurd f4 (not_le.mpr (WithTop.coe_lt_top r))
        | coe q =>
          have g1 : row.start < q := WithTop.coe_lt_coe.mp f3
          have g2 : q ≤ r := WithTop.coe_le_coe.mp f4
          refine logMass_le_wider (sub_pos.mpr (rpow_lt_rpow f1 g1 hb)) ?_ hx0
          have := rpow_le_rpow (by linarith) g2 hb.le
          linarith
    unfold rangeAt; linarith
  · unfold Row.IsRange at hi
    push Not at hi
    obtain ⟨x0, hx0⟩ := hi
    obtain ⟨seen, l, r, n⟩ := row
    have hx0 : seen = .failedAt x0 := hx0
    subst hx0
    have hs : 0 < x0 ^ b - l ^ b := hA' h.2.2.1
    have hlr : (l : WithTop ℝ) < r := lt_of_lt_of_le (WithTop.coe_lt_coe.mpr h.2.2.1) h.2.2.2
    set A := x0 ^ b - l ^ b
    refine ⟨n * (log (2 / A) + log (b * x0 ^ b / x0) - logMass (gap b l r) 1), n * (A / 2), by positivity,
      fun _ => by positivity, fun x hx => ?_⟩
    have hx0 : 0 < x := by linarith
    rw [row_exactAt h hb hx0, mul_assoc, ← mul_sub]
    refine mul_le_mul_of_nonneg_left ?_ hn.le
    have k1 := log_le_sub_one_of_pos (x := A / 2 * x) (by positivity)
    rw [log_mul (by positivity) hx0.ne', log_div hs.ne' two_ne_zero] at k1
    have k2 := logMass_mono (gap_pos hb hl hlr) one_pos hx
    unfold exactAt
    rw [log_div two_ne_zero hs.ne']
    linarith

end Surpyval
