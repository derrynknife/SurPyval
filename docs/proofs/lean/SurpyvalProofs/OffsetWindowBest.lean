import SurpyvalProofs.OffsetWindowChances

/-!
# The best Weibull with an offset in windows: strips and cells that cover everything

**Theorem 11h (a)** of `docs/proofs/offsets_mixtures.rst`. If strips of `s` cover all of `[0, s_∞]`, if on each the log-likelihood is at most `M` for every `b` from some `b^k` on, and if cells on which it
is at most `M` cover the rest of the strip, then no Weibull with an offset and a shape of 1 or more is above `M`, at any scale.

* `offsets_by_cells` says it of the offsets before the first known age, `best_by_cells_within` is its last sentence.
* `best_by_cells_all` and `best_by_cells_all_within` say both of every offset. The laws they speak of are, as on the page, those under which every window has a chance, which is to say that the offset is before the
  end of every window (`window_has_chance`): under any other a unit could not have been seen at all, and such a law has no likelihood for these data. The likelihood is written as a product (`likelihood`), which is
  `0` where what is known of a row has no chance: so it is for an offset at the first known age or after it (`likelihood_late`), but for the Exponential that starts at an exact first failure, which is a limit of
  earlier ones (`likelihood_limit`).

The log-likelihood is that for a density in the unit `u`: `exactCount rows * log u` more than in the unit of the data.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetWindow

variable {ι : Type*} [Fintype ι] {rows : ι → WindowRow}

/-- `s_∞ = -1 / d₀`, with `d₀ = (e0 - m) / u`: where the offset comes to the first known age. -/
noncomputable def lastPlace (m u e0 : ℝ) : ℝ := -1 / ((e0 - m) / u)

/-- A strip of `s` from `lo` to `hi`, a number `b0` from which on large shapes are settled apart, and cells in `(s, b)`. -/
structure Strip where
  /-- its first `s` -/
  lo : ℝ
  /-- its last `s` -/
  hi : ℝ
  /-- `b^k` -/
  b0 : ℝ
  /-- its cells, as sets of `(s, b)` -/
  cells : Set (Set (ℝ × ℝ))

/-- What is asked of a strip, for a ceiling `M`: it is one for every `b ≥ b0` and every scale; it is one on each cell, for every scale; and the cells cover the points of the strip with `c = b - s ≥ 0` and `b < b0`. -/
structure Strip.Settled (S : Strip) (rows : ι → WindowRow) (m u e0 M : ℝ) : Prop where
  large : ∀ s ∈ Icc S.lo S.hi, 0 < s → s < lastPlace m u e0 → ∀ b, S.b0 ≤ b → s ≤ b → ∀ a, chartWindow rows m u s a b ≤ M
  small : ∀ cell ∈ S.cells, ∀ p ∈ cell, 0 < p.1 → p.1 < lastPlace m u e0 → p.1 ≤ p.2 → ∀ a, chartWindow rows m u p.1 a p.2 ≤ M
  covers : ∀ s ∈ Icc S.lo S.hi, ∀ b, s ≤ b → b < S.b0 → ∃ cell ∈ S.cells, (s, b) ∈ cell

/-- **Theorem 11h (a).** Strips that cover `[0, s_∞]`, each settled for the ceiling `M`: no Weibull with an offset before the first known age and a shape of 1 or more is above `M`, at any scale. -/
theorem offsets_by_cells {m u e0 M : ℝ} (hu : 0 < u) (hm : e0 < m) (h0 : FirstKnown rows e0) {strips : Set Strip} (cover : ∀ s ∈ Icc 0 (lastPlace m u e0), ∃ S ∈ strips, s ∈ Icc S.lo S.hi)
    (settled : ∀ S ∈ strips, S.Settled rows m u e0 M) {gamma alpha beta : ℝ} (hg : Before rows gamma) (ha : 0 < alpha) (hb : 1 ≤ beta) :
    weibullWindow rows gamma alpha beta + exactCount rows * log u ≤ M := by
  have hg0 : gamma < e0 := (before_iff h0 gamma).mp hg
  have hw : 0 < m - gamma := by linarith
  have hw0 : 0 < m - e0 := by linarith
  rw [← weibull_is_chart (m := m) hu (by linarith) ha (by linarith) hg]
  have hs : 0 < u / (m - gamma) := by positivity
  have hlast : lastPlace m u e0 = u / (m - e0) := by
    have : e0 - m ≠ 0 := by linarith
    unfold lastPlace; field_simp; ring
  have hs2 : u / (m - gamma) < lastPlace m u e0 := by rw [hlast]; exact div_lt_div_of_pos_left hu hw0 (by linarith)
  have hsb : u / (m - gamma) ≤ u / (m - gamma) * beta := le_mul_of_one_le_right hs.le hb
  obtain ⟨S, hS, hin⟩ := cover _ ⟨hs.le, hs2.le⟩
  have H := settled S hS
  rcases le_or_gt S.b0 (u / (m - gamma) * beta) with h | h
  · exact H.large _ hin hs hs2 _ h hsb _
  · obtain ⟨cell, hc, hp⟩ := H.covers _ hin _ hsb h
    exact H.small cell hc _ hp hs hs2 hsb _

/-- **Theorem 11h (a)**, its last sentence: a Weibull within `ε` of `M` is within `ε` of every other. -/
theorem best_by_cells_within {m u e0 M ε : ℝ} (hu : 0 < u) (hm : e0 < m) (h0 : FirstKnown rows e0) {strips : Set Strip} (cover : ∀ s ∈ Icc 0 (lastPlace m u e0), ∃ S ∈ strips, s ∈ Icc S.lo S.hi)
    (settled : ∀ S ∈ strips, S.Settled rows m u e0 M) {gamma₀ alpha₀ beta₀ : ℝ} (near : M - ε ≤ weibullWindow rows gamma₀ alpha₀ beta₀ + exactCount rows * log u)
    {gamma alpha beta : ℝ} (hg : Before rows gamma) (ha : 0 < alpha) (hb : 1 ≤ beta) : weibullWindow rows gamma alpha beta ≤ weibullWindow rows gamma₀ alpha₀ beta₀ + ε := by
  have := offsets_by_cells hu hm h0 cover settled hg ha hb
  linarith

/-! ## Every offset -/

/-- The density of the Weibull at the age `t`: `0` before the offset, and at it `1 / alpha` for the shape 1. -/
noncomputable def densityAt (gamma alpha beta t : ℝ) : ℝ := if t < gamma then 0 else beta / alpha * ((t - gamma) / alpha) ^ (beta - 1) * exp (-offsetCum gamma alpha beta t)

/-- The chance of what is known of a unit, the density for an exact failure. -/
noncomputable def WindowRow.seenAt (row : WindowRow) (gamma alpha beta : ℝ) : ℝ :=
  match row.seen with
  | .exact x => densityAt gamma alpha beta x
  | .range p q => exp (-atStart (offsetCum gamma alpha beta) p) - fade (q.map (offsetCum gamma alpha beta))

/-- The chance to fail in the window. -/
noncomputable def WindowRow.windowAt (row : WindowRow) (gamma alpha beta : ℝ) : ℝ :=
  exp (-atStart (offsetCum gamma alpha beta) row.l) - fade (row.r.map (offsetCum gamma alpha beta))

/-- The likelihood: the product of the chances, each in its window, to the power of its weight. -/
noncomputable def likelihood (rows : ι → WindowRow) (gamma alpha beta : ℝ) : ℝ := ∏ i, ((rows i).seenAt gamma alpha beta / (rows i).windowAt gamma alpha beta) ^ (rows i).n

/-- With the offset before the first known age its log is the log-likelihood. -/
theorem likelihood_early (hr : ∀ i, (rows i).Legal) {gamma alpha beta : ℝ} (hg : Before rows gamma) (ha : 0 < alpha) (hb : 0 < beta) :
    likelihood rows gamma alpha beta = exp (weibullWindow rows gamma alpha beta) := by
  unfold likelihood weibullWindow windowLogLik
  rw [exp_sum]
  refine Finset.prod_congr rfl fun i _ => ?_
  have W := weibull_rises (gamma := gamma) ha hb
  rw [mul_comm, exp_mul]
  congr 1
  cases e : (rows i).seen with
  | range p q =>
    obtain ⟨h1, -, h3⟩ := range_is_chance W (hr i) e (hg i) fun t => hazAt t gamma alpha beta
    rw [h3, exp_log h1, WindowRow.seenAt, WindowRow.windowAt, e]
  | exact x =>
    obtain ⟨hx, h2, h3⟩ := W.exact_order (hr i) e (hg i)
    have hw := exact_hazard_pos W (hr i) e (hg i)
    have hp : 0 < (x - gamma) / alpha := div_pos (by linarith) ha
    have hh : 0 < beta / alpha * ((x - gamma) / alpha) ^ (beta - 1) := by positivity
    have e3 : 1 - exp (atStart (offsetCum gamma alpha beta) (rows i).l) * fade ((rows i).r.map (offsetCum gamma alpha beta)) =
        exp (atStart (offsetCum gamma alpha beta) (rows i).l) * (exp (-atStart (offsetCum gamma alpha beta) (rows i).l) - fade ((rows i).r.map (offsetCum gamma alpha beta))) := by
      rw [mul_sub, ← exp_add]; simp
    simp only [WindowRow.seenAt, WindowRow.windowAt, WindowRow.term, e, exactTerm, densityAt, not_lt.mpr hx.le, ite_false, hazAt]
    rw [logWithin_eq, e3, log_mul (exp_ne_zero _) hw.ne', log_exp, exp_sub, exp_sub, exp_log hh, exp_add, exp_log hw, exp_sub, exp_neg]
    field_simp

/-- A range that has ended by the offset has no chance. -/
lemma range_late {row : WindowRow} (hr : row.Legal) {p : WithBot ℝ} {q gamma alpha beta : ℝ} (e : row.seen = .range p q) (hg : q ≤ gamma) (hb : 0 < beta) : row.seenAt gamma alpha beta = 0 := by
  have hl := hr.2
  simp only [e] at hl
  have hp : atStart (offsetCum gamma alpha beta) p = 0 := by
    induction p with
    | bot => rfl
    | coe p => exact offsetCum_before hb ((hl.2.1 p q rfl rfl).le.trans hg)
  simp only [WindowRow.seenAt, e]
  rw [hp, WithTop.map_coe, offsetCum_before hb hg, fade_coe, sub_self]

/-- **An offset at the first known age or after it**: the likelihood is `0`, but where the offset is the first known age, that of an exact failure, and the shape is 1. -/
theorem likelihood_late (hr : ∀ i, (rows i).Legal) {e0 : ℝ} (h0 : FirstKnown rows e0) {gamma alpha beta : ℝ} (hg : e0 ≤ gamma) (hb : 1 ≤ beta) (hne : ¬ (gamma = e0 ∧ beta = 1)) :
    likelihood rows gamma alpha beta = 0 := by
  obtain ⟨i, hi⟩ := h0.2
  refine Finset.prod_eq_zero (Finset.mem_univ i) ?_
  have hs : (rows i).seenAt gamma alpha beta = 0 := by
    unfold WindowRow.seenAt
    unfold WindowRow.known at hi
    cases e : (rows i).seen with
    | exact x =>
      rw [e] at hi
      obtain rfl : x = e0 := WithTop.coe_injective hi
      simp only [densityAt]
      split_ifs with h
      · rfl
      · obtain rfl : x = gamma := le_antisymm hg (not_lt.mp h)
        have hb1 : beta - 1 ≠ 0 := fun h => hne ⟨rfl, by linarith⟩
        rw [sub_self, zero_div, zero_rpow hb1]; simp
    | range p q =>
      rw [e] at hi
      obtain rfl : q = (e0 : WithTop ℝ) := hi
      have h := range_late (hr i) e hg (by linarith : 0 < beta) (alpha := alpha)
      simpa only [WindowRow.seenAt, e] using h
  rw [hs, zero_div, zero_rpow (hr i).1.ne']

/-- **With ranges alone it is `0` for every shape**, also one below 1, at the first known age and after it. -/
theorem likelihood_late_any_shape (hr : ∀ i, (rows i).Legal) (hn : ∀ i x, (rows i).seen ≠ .exact x) {e0 : ℝ} (h0 : FirstKnown rows e0) {gamma alpha beta : ℝ} (hg : e0 ≤ gamma) (hb : 0 < beta) :
    likelihood rows gamma alpha beta = 0 := by
  obtain ⟨i, hi⟩ := h0.2
  refine Finset.prod_eq_zero (Finset.mem_univ i) ?_
  have hs : (rows i).seenAt gamma alpha beta = 0 := by
    unfold WindowRow.known at hi
    cases e : (rows i).seen with
    | exact x => exact absurd e (hn i x)
    | range p q =>
      rw [e] at hi
      obtain rfl : q = (e0 : WithTop ℝ) := hi
      exact range_late (hr i) e hg hb
  rw [hs, zero_div, zero_rpow (hr i).1.ne']

/-- The Exponential `H = (t - gamma)_+ / alpha` moves continuously with its offset. -/
lemma exponential_cum_cont (alpha t : ℝ) : Continuous fun gamma => offsetCum gamma alpha 1 t := by
  have e : (fun gamma => offsetCum gamma alpha 1 t) = fun gamma => max (t - gamma) 0 / alpha := funext fun gamma => by rw [offsetCum, rpow_one]
  rw [e]
  fun_prop

/-- The chance of a window, or of a range, under it too. -/
lemma exponential_stretch_cont (alpha : ℝ) (p : WithBot ℝ) (q : WithTop ℝ) : Continuous fun gamma => exp (-atStart (offsetCum gamma alpha 1) p) - fade (q.map (offsetCum gamma alpha 1)) := by
  refine Continuous.sub ?_ ?_
  · induction p with
    | bot => simpa using continuous_const
    | coe p => exact (exponential_cum_cont alpha p).neg.rexp
  · induction q with
    | top => simpa using continuous_const
    | coe q => exact (exponential_cum_cont alpha q).neg.rexp

/-- **The Exponential that starts at the first known age** is the limit of those that start before it, where it gives every window a chance. -/
theorem likelihood_limit (hr : ∀ i, (rows i).Legal) {e0 : ℝ} (h0 : FirstKnown rows e0) (alpha : ℝ) (hw : ∀ i, 0 < (rows i).windowAt e0 alpha 1) :
    Tendsto (fun gamma => likelihood rows gamma alpha 1) (𝓝[<] e0) (𝓝 (likelihood rows e0 alpha 1)) := by
  unfold likelihood
  refine tendsto_finsetProd _ fun i _ => ?_
  have h1 : Tendsto (fun gamma => (rows i).windowAt gamma alpha 1) (𝓝[<] e0) (𝓝 ((rows i).windowAt e0 alpha 1)) :=
    ((exponential_stretch_cont alpha (rows i).l (rows i).r).tendsto e0).mono_left nhdsWithin_le_nhds
  have h2 : Tendsto (fun gamma => (rows i).seenAt gamma alpha 1) (𝓝[<] e0) (𝓝 ((rows i).seenAt e0 alpha 1)) := by
    unfold WindowRow.seenAt
    have hk := h0.1 i
    unfold WindowRow.known at hk
    cases e : (rows i).seen with
    | range p q => exact ((exponential_stretch_cont alpha p q).tendsto e0).mono_left nhdsWithin_le_nhds
    | exact x =>
      rw [e] at hk
      have hx : e0 ≤ x := WithTop.coe_le_coe.mp hk
      have e1 : ∀ gamma ≤ e0, densityAt gamma alpha 1 x = 1 / alpha * exp (-offsetCum gamma alpha 1 x) := fun gamma hg => by
        rw [densityAt, ite_eq_right (not_lt.mpr (hg.trans hx)), sub_self, rpow_zero, mul_one]
      simp only
      rw [e1 e0 le_rfl]
      have h3 : Tendsto (fun gamma => 1 / alpha * exp (-offsetCum gamma alpha 1 x)) (𝓝[<] e0) (𝓝 (1 / alpha * exp (-offsetCum e0 alpha 1 x))) :=
        ((continuous_const.mul (exponential_cum_cont alpha x).neg.rexp).tendsto e0).mono_left nhdsWithin_le_nhds
      refine h3.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with gamma hg
      exact (e1 gamma (le_of_lt hg)).symm
  exact (h2.div h1 (hw i).ne').rpow_const (Or.inr (hr i).1.le)

/-- **Which laws the theorem speaks of.** A window has a chance exactly if the offset is before its end, so always if it has none; else its chance is `0`, and no unit could have been seen in it. -/
theorem window_has_chance {row : WindowRow} (hr : row.Legal) {gamma alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) :
    (0 < row.windowAt gamma alpha beta ↔ (gamma : WithTop ℝ) < row.r) ∧ (row.windowAt gamma alpha beta = 0 ↔ row.r ≤ (gamma : WithTop ℝ)) := by
  have W := weibull_rises (gamma := gamma) ha hb
  have order : ∀ a b : ℝ, row.l = a → row.r = b → a < b := by
    intro a b h1 h2
    have h := hr.2
    cases e : row.seen with
    | exact x =>
      simp only [e, h1, h2] at h
      exact (WithBot.coe_lt_coe.mp h.1).trans_le (WithTop.coe_le_coe.mp h.2)
    | range p q =>
      simp only [e, h1, h2] at h
      obtain ⟨k1, k2, k3⟩ := h
      induction p with
      | bot => simp at k1
      | coe p =>
        induction q with
        | top => simp at k3
        | coe q => exact (WithBot.coe_le_coe.mp k1).trans_lt ((k2 p q rfl rfl).trans_le (WithTop.coe_le_coe.mp k3))
  have before : (gamma : WithTop ℝ) < row.r → 0 < row.windowAt gamma alpha beta := fun h => sub_pos.mpr (fade_lt (W.start_lt_end order h))
  have after : row.r ≤ (gamma : WithTop ℝ) → row.windowAt gamma alpha beta = 0 := fun h => by
    unfold WindowRow.windowAt
    generalize row.r = r at *
    generalize row.l = l at *
    induction r with
    | top => simp at h
    | coe r =>
      have h' : r ≤ gamma := WithTop.coe_le_coe.mp h
      have e1 : atStart (offsetCum gamma alpha beta) l = 0 := by
        induction l with
        | bot => rfl
        | coe l => exact offsetCum_before hb ((order l r rfl rfl).le.trans h')
      rw [e1, WithTop.map_coe, offsetCum_before hb h', fade_coe, sub_self]
  constructor
  · refine ⟨fun h => ?_, before⟩
    by_contra hn
    exact h.ne' (after (not_lt.mp hn))
  · refine ⟨fun h => ?_, after⟩
    by_contra hn
    exact (before (not_le.mp hn)).ne' h

/-- **Theorem 11h (a), for every offset.** Under the conditions of `offsets_by_cells` no Weibull with an offset, anywhere, and a shape of 1 or more has a likelihood above `e^M` (for a density in the unit `u`), if it
gives every window a chance (`window_has_chance`): a unit in a window without one could not have been seen. -/
theorem best_by_cells_all (hr : ∀ i, (rows i).Legal) {m u e0 M : ℝ} (hu : 0 < u) (hm : e0 < m) (h0 : FirstKnown rows e0) {strips : Set Strip}
    (cover : ∀ s ∈ Icc 0 (lastPlace m u e0), ∃ S ∈ strips, s ∈ Icc S.lo S.hi) (settled : ∀ S ∈ strips, S.Settled rows m u e0 M) {gamma alpha beta : ℝ} (ha : 0 < alpha) (hb : 1 ≤ beta)
    (hw : ∀ i, 0 < (rows i).windowAt gamma alpha beta) : likelihood rows gamma alpha beta * u ^ exactCount rows ≤ exp M := by
  have early : ∀ gamma < e0, ∀ beta, 1 ≤ beta → likelihood rows gamma alpha beta * u ^ exactCount rows ≤ exp M := fun gamma hg beta hb => by
    have hB := (before_iff h0 gamma).mpr hg
    rw [likelihood_early hr hB ha (by linarith), rpow_def_of_pos hu, ← exp_add, exp_le_exp, mul_comm (log u)]
    exact offsets_by_cells hu hm h0 cover settled hB ha hb
  rcases lt_or_ge gamma e0 with h | h
  · exact early gamma h beta hb
  · by_cases hne : gamma = e0 ∧ beta = 1
    · obtain ⟨rfl, rfl⟩ := hne
      refine le_of_tendsto ((likelihood_limit hr h0 alpha hw).mul_const _) ?_
      filter_upwards [self_mem_nhdsWithin] with gamma hg
      exact early gamma hg 1 le_rfl
    · rw [likelihood_late hr h0 h hb hne, zero_mul]
      exact (exp_pos M).le

/-- **Its last sentence, for every offset**: if the log-likelihood of a law is `M - ε` or more, that of no law that gives every window a chance is above it by more than `ε`. -/
theorem best_by_cells_all_within (hr : ∀ i, (rows i).Legal) {m u e0 M ε : ℝ} (hu : 0 < u) (hm : e0 < m) (h0 : FirstKnown rows e0) {strips : Set Strip}
    (cover : ∀ s ∈ Icc 0 (lastPlace m u e0), ∃ S ∈ strips, s ∈ Icc S.lo S.hi) (settled : ∀ S ∈ strips, S.Settled rows m u e0 M) {gamma₀ alpha₀ beta₀ : ℝ}
    (near : exp (M - ε) ≤ likelihood rows gamma₀ alpha₀ beta₀ * u ^ exactCount rows) {gamma alpha beta : ℝ} (ha : 0 < alpha) (hb : 1 ≤ beta) (hw : ∀ i, 0 < (rows i).windowAt gamma alpha beta) :
    likelihood rows gamma alpha beta ≤ exp ε * likelihood rows gamma₀ alpha₀ beta₀ := by
  have h1 := best_by_cells_all hr hu hm h0 cover settled ha hb hw
  have h2 : exp M = exp ε * exp (M - ε) := by rw [← exp_add]; ring_nf
  have h3 := mul_le_mul_of_nonneg_left near (exp_pos ε).le
  refine le_of_mul_le_mul_right ?_ (rpow_pos_of_pos hu (exactCount rows))
  linarith

end Surpyval.OffsetWindow
