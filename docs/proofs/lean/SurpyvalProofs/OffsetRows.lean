import SurpyvalProofs.Definitions

/-!
# A Weibull with an offset: the data and the log-likelihood

What the theorems on offsets (`docs/proofs/offsets_mixtures.rst`) are about, so the part to compare with the package.

* An `OffsetRow` is a row of `Weibull.fit(x, c, n, tl, tr, offset=True)`. It is a `Row` of `Definitions.lean` but for one thing: an age
  can be below 0, as an offset can, so a unit watched from the start has the window's start `⊥` (`tl = -inf`) and not `0`.
* A `Lifetime` is a survival function with a density. `OffsetRow.logLik` is the log-likelihood of a row for any of them, by the
  chance (or the density) of what is known over the chance of the window. So one definition serves the three laws that are compared:
  `offsetWeibull`, `offsetExponential` and `gumbel` (of the smallest value, `surpyval.Gumbel`).
* `offsetLogLik rows gamma alpha beta` is `model.log_likelihood_at` of the Weibull with the offset `gamma`, the scale `alpha` and the shape `beta`.

`offsetLogLik_less` shows that this is the log-likelihood of `Definitions.lean` on the rows whose ages are taken from the offset, and
`0` where they are before it (`OffsetRow.less`): Theorem 1 (a) of the page for a Weibull.

As there, `Real.log 0` is `0` here and not minus infinity. For an offset below the first age at which a unit is known to have failed
no log is taken of `0` (`OffsetRow.seenChance_pos`, `OffsetRow.windowChance_pos`), and the theorems are about those offsets.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## The laws -/

/-- A law of the age at failure: `sf t` is the chance to live longer than `t`, and `df t` the density. -/
structure Lifetime where
  /-- the survival function -/
  sf : ℝ → ℝ
  /-- the density -/
  df : ℝ → ℝ

/-- The Weibull with the offset `gamma`: nobody fails up to `gamma`, and `t - gamma` is a Weibull after it. -/
noncomputable def offsetWeibull (gamma alpha beta : ℝ) : Lifetime where
  sf t := if t ≤ gamma then 1 else surv alpha beta (t - gamma)
  df t := if t ≤ gamma then 0 else dens alpha beta (t - gamma)

/-- The Exponential with the offset `gamma` and the rate `rate`. -/
noncomputable def offsetExponential (gamma rate : ℝ) : Lifetime where
  sf t := if t < gamma then 1 else exp (-(rate * (t - gamma)))
  df t := if t < gamma then 0 else rate * exp (-(rate * (t - gamma)))

/-- The Gumbel of the smallest value, with the place `mu` and the scale `sigma`. -/
noncomputable def gumbel (mu sigma : ℝ) : Lifetime where
  sf t := exp (-exp ((t - mu) / sigma))
  df t := 1 / sigma * exp ((t - mu) / sigma) * exp (-exp ((t - mu) / sigma))

/-! ## The data -/

/-- One row of the data, `n` units of which the same is known. The ages can be any numbers. -/
structure OffsetRow where
  /-- what is known (`x` and `c`) -/
  seen : Seen
  /-- the start of the window (`tl`); `⊥` for a unit watched from the start -/
  l : WithBot ℝ
  /-- the end of the window (`tr`); `⊤` for a window without an end -/
  r : WithTop ℝ
  /-- how many units (`n`), or a weight -/
  n : ℝ

/-- The rows that make sense, as in `Row.Legal`: a weight above `0`, and ages in the window. -/
def OffsetRow.Legal (row : OffsetRow) : Prop :=
  0 < row.n ∧
    match row.seen with
    | .failedAt x => row.l < x ∧ (x : WithTop ℝ) ≤ row.r
    | .running x => row.l ≤ x ∧ (x : WithTop ℝ) < row.r
    | .failedBy x => row.l < x ∧ (x : WithTop ℝ) ≤ row.r
    | .failedBetween a b => row.l ≤ a ∧ a < b ∧ (b : WithTop ℝ) ≤ row.r

/-- The age at which the unit is known to have failed, or by which it is. A unit still running is known to fail by the end of
its window, if that has one. -/
def OffsetRow.knownBy (row : OffsetRow) : WithTop ℝ :=
  match row.seen with
  | .failedAt x => x
  | .running _ => row.r
  | .failedBy x => x
  | .failedBetween _ b => b

/-! ## The log-likelihood -/

/-- The chance to live past the start of a window, which is `1` for one from the start. -/
noncomputable def Lifetime.past (L : Lifetime) : WithBot ℝ → ℝ
  | ⊥ => 1
  | (p : ℝ) => L.sf p

/-- The chance to live past the end of a window, which is `0` for one without an end. -/
noncomputable def Lifetime.beyond (L : Lifetime) : WithTop ℝ → ℝ
  | ⊤ => 0
  | (q : ℝ) => L.sf q

/-- The chance of what is known of a unit, the density for a failure at a known age. -/
noncomputable def OffsetRow.seenChance (L : Lifetime) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt x => L.df x
  | .running x => L.sf x - L.beyond row.r
  | .failedBy x => L.past row.l - L.sf x
  | .failedBetween a b => L.sf a - L.sf b

/-- The chance of its window. -/
noncomputable def OffsetRow.windowChance (L : Lifetime) (row : OffsetRow) : ℝ := L.past row.l - L.beyond row.r

/-- What a row adds to the log-likelihood. -/
noncomputable def OffsetRow.logLik (L : Lifetime) (row : OffsetRow) : ℝ :=
  row.n * (log (row.seenChance L) - log (row.windowChance L))

/-- The log-likelihood of the data for a law. -/
noncomputable def lawLogLik (rows : List OffsetRow) (L : Lifetime) : ℝ := (rows.map (OffsetRow.logLik L)).sum

/-- The log-likelihood of the Weibull with the offset `gamma`, the scale `alpha` and the shape `beta`. -/
noncomputable def offsetLogLik (rows : List OffsetRow) (gamma alpha beta : ℝ) : ℝ :=
  lawLogLik rows (offsetWeibull gamma alpha beta)

/-! ## Peaks -/

/-- `(gamma, alpha, beta)` is a peak of the likelihood of the Weibulls with an offset, as on the page: a local maximum. Near it, in
the three parameters at once, no point is higher. -/
def IsOffsetPeak (rows : List OffsetRow) (gamma alpha beta : ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧
    ∀ᶠ p : ℝ × ℝ × ℝ in 𝓝 (gamma, alpha, beta), offsetLogLik rows p.1 p.2.1 p.2.2 ≤ offsetLogLik rows gamma alpha beta

/-! ## The rows with their ages taken from the offset -/

/-- The row as the Weibull without an offset sees it: each age less the offset, and `0` for an age before it. -/
def OffsetRow.less (gamma : ℝ) (row : OffsetRow) : Row where
  seen := match row.seen with
    | .failedAt x => .failedAt (max (x - gamma) 0)
    | .running x => .running (max (x - gamma) 0)
    | .failedBy x => .failedBy (max (x - gamma) 0)
    | .failedBetween a b => .failedBetween (max (a - gamma) 0) (max (b - gamma) 0)
  l := match row.l with
    | ⊥ => 0
    | (p : ℝ) => max (p - gamma) 0
  r := match row.r with
    | ⊤ => ⊤
    | (q : ℝ) => ((max (q - gamma) 0 : ℝ) : WithTop ℝ)
  n := row.n

lemma sf_less {alpha beta : ℝ} (hb : 0 < beta) (gamma t : ℝ) :
    (offsetWeibull gamma alpha beta).sf t = surv alpha beta (max (t - gamma) 0) := by
  simp only [offsetWeibull]
  split_ifs with h
  · rw [max_eq_right (by linarith), surv_zero hb]
  · rw [max_eq_left (by linarith)]

/-- The offset is below every age at which the row's unit is known to have failed. -/
def OffsetRow.After (gamma : ℝ) (row : OffsetRow) : Prop := (gamma : WithTop ℝ) < row.knownBy

lemma OffsetRow.window_less {row : OffsetRow} {gamma alpha beta : ℝ} (hb : 0 < beta) :
    row.windowChance (offsetWeibull gamma alpha beta) = (row.less gamma).windowChance alpha beta := by
  obtain ⟨seen, l, r, n⟩ := row
  unfold Row.windowChance OffsetRow.windowChance OffsetRow.less
  induction l <;> induction r <;> simp [Lifetime.past, Lifetime.beyond, between, sf_less hb, surv_zero hb]

lemma OffsetRow.seen_less {row : OffsetRow} {gamma alpha beta : ℝ} (hb : 0 < beta) (h : row.After gamma) :
    row.seenChance (offsetWeibull gamma alpha beta) = (row.less gamma).seenChance alpha beta := by
  obtain ⟨seen, l, r, n⟩ := row
  unfold Row.seenChance OffsetRow.seenChance OffsetRow.less
  cases seen with
  | failedAt x =>
    have hx : gamma < x := WithTop.coe_lt_coe.mp h
    simp only [offsetWeibull, not_le.mpr hx, ite_false]
    rw [max_eq_left (by linarith)]
  | running x => induction r <;> simp [Lifetime.beyond, between, sf_less hb]
  | failedBy x => induction l <;> simp [Lifetime.past, between, sf_less hb, surv_zero hb]
  | failedBetween a b => simp [between, sf_less hb]

/-- Theorem 1 (a) of the page, for one row. -/
lemma OffsetRow.logLik_less {row : OffsetRow} {gamma alpha beta : ℝ} (hb : 0 < beta) (h : row.After gamma) :
    row.logLik (offsetWeibull gamma alpha beta) = (row.less gamma).logLik alpha beta := by
  unfold OffsetRow.logLik Row.logLik
  rw [OffsetRow.seen_less hb h, OffsetRow.window_less hb]
  rfl

/-- **Theorem 1 (a).** With an offset below every age at which a unit is known to have failed, the likelihood is that of the
Weibull without an offset on the ages less the offset. -/
theorem offsetLogLik_less {rows : List OffsetRow} {gamma alpha beta : ℝ} (hb : 0 < beta) (h : ∀ row ∈ rows, row.After gamma) :
    offsetLogLik rows gamma alpha beta = logLik (rows.map (OffsetRow.less gamma)) alpha beta := by
  unfold offsetLogLik lawLogLik logLik
  rw [List.map_map]
  congr 1
  exact List.map_congr_left fun row hrow => OffsetRow.logLik_less hb (h row hrow)

/-- The rows so moved make sense. -/
lemma OffsetRow.less_legal {row : OffsetRow} (h : row.Legal) {gamma : ℝ} (hg : row.After gamma) : (row.less gamma).Legal := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  have up : ∀ {q : ℝ}, gamma < q → ∀ {p : ℝ}, p < q → max (p - gamma) 0 < max (q - gamma) 0 := by
    intro q hq p hp
    exact lt_max_of_lt_left (max_lt (by linarith) (by linarith))
  have upl : ∀ {p q : ℝ}, p ≤ q → max (p - gamma) 0 ≤ max (q - gamma) 0 := fun hp => max_le_max (by linarith) le_rfl
  refine ⟨hn, ?_, ?_⟩
  · induction l with
    | bot => exact le_rfl
    | coe l => exact le_max_right _ _
  · cases seen with
    | failedAt x =>
      have hx : gamma < x := WithTop.coe_lt_coe.mp hg
      refine ⟨?_, ?_⟩
      · induction l with
        | bot => exact lt_max_of_lt_left (sub_pos.mpr hx)
        | coe l => exact up hx (WithBot.coe_lt_coe.mp h.1)
      · induction r with
        | top => exact le_top
        | coe r => exact WithTop.coe_le_coe.mpr (upl (WithTop.coe_le_coe.mp h.2))
    | running x =>
      refine ⟨?_, ?_⟩
      · induction l with
        | bot => exact le_max_right _ _
        | coe l => exact upl (WithBot.coe_le_coe.mp h.1)
      · induction r with
        | top => exact WithTop.coe_lt_top _
        | coe r => exact WithTop.coe_lt_coe.mpr (up (WithTop.coe_lt_coe.mp hg) (WithTop.coe_lt_coe.mp h.2))
    | failedBy x =>
      have hx : gamma < x := WithTop.coe_lt_coe.mp hg
      refine ⟨?_, ?_⟩
      · induction l with
        | bot => exact lt_max_of_lt_left (sub_pos.mpr hx)
        | coe l => exact up hx (WithBot.coe_lt_coe.mp h.1)
      · induction r with
        | top => exact le_top
        | coe r => exact WithTop.coe_le_coe.mpr (upl (WithTop.coe_le_coe.mp h.2))
    | failedBetween a b =>
      have hx : gamma < b := WithTop.coe_lt_coe.mp hg
      refine ⟨?_, up hx h.2.1, ?_⟩
      · induction l with
        | bot => exact le_max_right _ _
        | coe l => exact upl (WithBot.coe_le_coe.mp h.1)
      · induction r with
        | top => exact le_top
        | coe r => exact WithTop.coe_le_coe.mpr (upl (WithTop.coe_le_coe.mp h.2.2))

/-- What is known of a legal row has a chance above `0`, for an offset below every age at which its unit is known to have failed. -/
lemma OffsetRow.seenChance_pos {row : OffsetRow} (h : row.Legal) {gamma alpha beta : ℝ} (hg : row.After gamma) (ha : 0 < alpha)
    (hb : 0 < beta) : 0 < row.seenChance (offsetWeibull gamma alpha beta) := by
  rw [OffsetRow.seen_less hb hg]
  exact Row.seenChance_pos (OffsetRow.less_legal h hg) ha hb

/-- So has its window. -/
lemma OffsetRow.windowChance_pos {row : OffsetRow} (h : row.Legal) {gamma alpha beta : ℝ} (hg : row.After gamma) (ha : 0 < alpha)
    (hb : 0 < beta) : 0 < row.windowChance (offsetWeibull gamma alpha beta) := by
  rw [OffsetRow.window_less hb]
  exact Row.windowChance_pos (OffsetRow.less_legal h hg) ha hb

end Surpyval

#print axioms Surpyval.offsetLogLik_less
#print axioms Surpyval.OffsetRow.seenChance_pos
#print axioms Surpyval.OffsetRow.windowChance_pos
