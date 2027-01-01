import SurpyvalProofs.MeasureWindowMomentsSteep
import SurpyvalProofs.MeasureWindowMomentsFlat

/-!
# Fitting a Weibull by its moments to ages seen through windows: the power law with the mean of the ages

Theorem 38 of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MOM"`), case by case. The data and the equations are those of
`MeasureWindowMoments.lean`. `powered k j` is the sum of the means of `X ^ j` under the power law with the exponent `k`, each given the window of its unit. `IsPower k` says that the
power law with this exponent has the mean of the ages, and that in each window without an end `k < -1`, if it starts after 0, or `k < -1 / e`, if it starts at 0. `SquareFinite k`
asks for `k < -2` and `k < -2 / e` in the same way.

* `one_power`: at most one exponent has the mean of the ages.
* `solves_below`: with such a `k` and `SquareFinite k`, if the mean square of the ages is below that of the power law, and not every unit failed at the last age or at the end of its
  window, some Weibull solves both equations.
* `solves_infinite`: it is so whatever the mean square of the ages is, if some window `(a, ∞)` has `a > 0` and `k ≥ -2`, or some window is `(0, ∞)` and `k > -2 / e`. The case
  `k = -2 / e` is in `MeasureWindowMomentsEdge.lean`.
* `solves_no_power`: and if some window is `(0, ∞)`, all windows without an end start at 0, and the power law with `k = -1 / e` has a sum of means that is no more than that of the
  ages, where the windows `(0, ∞)` count as 0.
* `none_above`: if of any two windows one starts no later and ends no later than the other, and the mean square of the ages is not below that of the power law, none does.

That one of these cases is always there is in `MeasureWindowMomentsAnswer.lean`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureWindowMomentsExist

open MeasureWindowMeans MeasureWindowWeibull MeasureWindowMomentsLimits MeasureWindowPowerLaws MeasureWindowMoments MeasureWindowMomentsSteep MeasureWindowMomentsFlat

set_option linter.unusedSectionVars false
set_option autoImplicit false

variable {ι : Type*} [Fintype ι]

/-! ## The power law with the mean of the ages -/

/-- The sum of the means of `X ^ j` under the power law with the exponent `k`, each given the window of its unit. -/
noncomputable def _root_.Surpyval.MeasureWindowMoments.AgesInWindows.powered (D : AgesInWindows ι) (k : ℝ) (j : ℕ) : ℝ := ∑ i, D.n i * powerMean k j (D.a i) (D.b i)

/-- The power law with the exponent `k` has a place in all the windows, and the mean of the ages. -/
def _root_.Surpyval.MeasureWindowMoments.AgesInWindows.IsPower (D : AgesInWindows ι) (k : ℝ) : Prop := (∀ i, Placed k 1 (D.a i) (D.b i)) ∧ D.powered k 1 = D.total 1

/-- The mean square of the power law with the exponent `k` counts as finite: a window without an end asks for `k < -2` if it starts after 0, and for `k < -2 / e` if it starts at 0. -/
def _root_.Surpyval.MeasureWindowMoments.AgesInWindows.SquareFinite (D : AgesInWindows ι) (k : ℝ) : Prop := ∀ i, Placed k 2 (D.a i) (D.b i)

variable [Nonempty ι] (D : AgesInWindows ι) {k k' : ℝ}

lemma total_pos : 0 < D.total 1 :=
  Finset.sum_pos (fun i _ => by rw [pow_one]; exact mul_pos (D.weight i) ((D.start i).trans_lt (D.after i))) Finset.univ_nonempty

lemma powered_lt {j : ℕ} (hj : 1 ≤ j) (h : ∀ i, Placed k' j (D.a i) (D.b i)) (hk : k < k') (hs : (∃ i, 0 < D.a i) ∨ 0 < k') : D.powered k j < D.powered k' j := by
  refine Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left (powerMean_mono hj (D.start i) (D.lt i) (h i) hk.le) (D.weight i).le) ?_
  rcases hs with ⟨i, hi⟩ | hs
  · exact ⟨i, Finset.mem_univ i, mul_lt_mul_of_pos_left (powerMean_lt hj (D.start i) (D.lt i) (h i) hk (Or.inl hi)) (D.weight i)⟩
  · obtain ⟨i⟩ := ‹Nonempty ι›
    exact ⟨i, Finset.mem_univ i, mul_lt_mul_of_pos_left (powerMean_lt hj (D.start i) (D.lt i) (h i) hk (Or.inr hs)) (D.weight i)⟩

lemma powered_zero {j : ℕ} (h : ¬∃ i, 0 < D.a i) (hk : k ≤ 0) : D.powered k j = 0 :=
  Finset.sum_eq_zero fun i _ => by
    rw [show D.a i = 0 from le_antisymm (not_lt.mp fun p => h ⟨i, p⟩) (D.start i), powerMean_zero hk, mul_zero]

/-- Below an exponent whose power law has at most the mean of the ages the mean is below theirs. -/
lemma powered_below (h : ∀ i, Placed k' 1 (D.a i) (D.b i)) (hk : k < k') (h1 : D.powered k' 1 ≤ D.total 1) : D.powered k 1 < D.total 1 := by
  by_cases hs : (∃ i, 0 < D.a i) ∨ 0 < k'
  · exact (powered_lt D le_rfl h hk hs).trans_le h1
  · rw [not_or] at hs
    rw [powered_zero D hs.1 (hk.le.trans (not_lt.mp hs.2))]; exact total_pos D

lemma powered_above (h : ∀ i, Placed k' 1 (D.a i) (D.b i)) (hk : k < k') (h1 : D.total 1 ≤ D.powered k 1) : D.total 1 < D.powered k' 1 := by
  by_contra q
  exact not_lt.mpr h1 (powered_below D h hk (not_lt.mp q))

/-- At most one power law has the mean of the ages. -/
theorem one_power (h : D.IsPower k) (h' : D.IsPower k') : k = k' := by
  rcases lt_trichotomy k k' with l | l | l
  · exact absurd h.2 (powered_below D h'.1 l h'.2.le).ne
  · exact l
  · exact absurd h'.2 (powered_below D h.1 l h.2.le).ne

lemma powered_cont {j : ℕ} (hj : 1 ≤ j) (h : ∀ i, Placed k j (D.a i) (D.b i)) : Tendsto (fun q => D.powered q j) (𝓝 k) (𝓝 (D.powered k j)) :=
  tendsto_finsetSum _ fun i _ => (powerMean_cont hj (D.start i) (D.lt i) (h i)).const_mul _

/-- With all ends finite and `β > 0` it is the sum of Theorem 39. -/
lemma powered_eq (j : ℕ) {β : ℝ} (hβ : 0 < β) : D.powered β j = D.under (fun x => x ^ (β - 1)) j :=
  Finset.sum_congr rfl fun i _ => by rw [powerMean_of (Or.inr hβ)]

/-! ## Low shapes -/

/-- The mean of `X ^ j` under the Weibull with the shape `1 / (n + 1)` and the rate `1 - k (n + 1)`, added up. -/
noncomputable def _root_.Surpyval.MeasureWindowMoments.AgesInWindows.flat (D : AgesInWindows ι) (k : ℝ) (j n : ℕ) : ℝ := D.under (rate (1 - k * (n + 1)) (1 / (n + 1))) j

lemma flat_lim {j : ℕ} (hk : k < 0) (hj : 1 ≤ j) (h : ∀ i, Placed k j (D.a i) (D.b i)) : Tendsto (fun n => D.flat k j n) atTop (𝓝 (D.powered k j)) :=
  tendsto_finsetSum _ fun i _ => (mean_flat hk hj (D.start i) (D.lt i) (h i)).const_mul _

lemma flat_rate (hk : k < 0) (n : ℕ) : 0 < 1 - k * ((n : ℝ) + 1) := by
  have := mul_pos (neg_pos.mpr hk) (show (0 : ℝ) < n + 1 by positivity)
  linarith

/-- Some shapes as low as one likes have a Weibull with the mean of the ages and a mean square that is above theirs, if these Weibulls have in the end a mean below theirs and a
mean square above. -/
lemma some_flat (hk : k < 0) (h1 : ∀ᶠ n in atTop, D.flat k 1 n < D.total 1) (h2 : ∀ᶠ n in atTop, D.total 2 < D.flat k 2 n)
    (h3 : (∃ i, D.b i = ⊤) ∨ ∀ β : ℝ, 0 < β → D.total 1 < D.powered β 1) : ∃ c β, 0 < c ∧ 0 < β ∧ D.under (rate c β) 1 = D.total 1 ∧ D.total 2 < D.under (rate c β) 2 := by
  obtain ⟨n, q1, q2⟩ := (h1.and h2).exists
  have hβ : (0 : ℝ) < 1 / ((n : ℝ) + 1) := by positivity
  have hc := flat_rate hk n
  obtain ⟨c, hc', e⟩ := (rate_iff D hβ).mpr (h3.imp id fun h => by rw [← powered_eq D 1 hβ]; exact h _ hβ)
  have l : c < 1 - k * ((n : ℝ) + 1) := by
    by_contra q
    have q1 : D.under (rate (1 - k * ((n : ℝ) + 1)) (1 / (n + 1))) 1 < D.total 1 := q1
    rcases (not_lt.mp q).eq_or_lt with e' | l
    · rw [e', e] at q1; exact lt_irrefl _ q1
    · have := under_falls D hc l hβ le_rfl (k := 1); rw [e] at this; exact lt_asymm this q1
  exact ⟨c, _, hc', hβ, e, lt_trans q2 (under_falls D hc' l hβ (by norm_num))⟩

lemma unit_le {c β : ℝ} (hc : 0 < c) (hβ : 0 < β) (j : ℕ) (i : ι) : D.n i * meanPower (rate c β) j (D.a i) (D.b i) ≤ D.under (rate c β) j :=
  Finset.single_le_sum (f := fun i => D.n i * meanPower (rate c β) j (D.a i) (D.b i)) (fun i _ => mul_nonneg (D.weight i).le (mean_nonneg hc hβ (D.start i))) (Finset.mem_univ i)

/-- All shapes have a scale if the power law with the mean of the ages has an exponent of at most 0. -/
lemma all_shapes (h : D.IsPower k) (hk : k ≤ 0) : (∃ i, D.b i = ⊤) ∨ ∀ β : ℝ, 0 < β → D.total 1 < D.powered β 1 := by
  by_cases ht : ∃ i, D.b i = ⊤
  · exact Or.inl ht
  · exact Or.inr fun β hβ => powered_above D (fun i q => absurd ⟨i, q⟩ ht) (hk.trans_lt hβ) h.2.ge

lemma finite_ends (h : ∀ i, Placed k 1 (D.a i) (D.b i)) (hk : 0 ≤ k) (i : ι) : D.b i ≠ ⊤ := fun q => not_lt.mpr hk ((h i).neg (D.start i) q)

/-- **Theorem 38, part 1, a finite `W`**: if the mean square of the ages is below that of the power law with their mean, and not every unit failed at the last age or at the end of
its window, some Weibull solves both equations. The windows can be any. -/
theorem solves_below (hg : ¬D.Gathered) (h : D.IsPower k) (hs : D.SquareFinite k) (h2 : D.total 2 < D.powered k 2) : ∃ α β, 0 < α ∧ 0 < β ∧ D.Solves α β := by
  obtain ⟨c₁, β₁, hc₁, hβ₁, e₁, s₁⟩ := some_steep D hg
  suffices ∃ c β, 0 < c ∧ 0 < β ∧ D.under (rate c β) 1 = D.total 1 ∧ D.total 2 < D.under (rate c β) 2 by
    obtain ⟨c, β, hc, hβ, e, s⟩ := this
    exact some_between D hc hβ hc₁ hβ₁ e e₁ s.le s₁.le
  rcases le_or_gt k 0 with hk | hk
  · have near : ∀ᶠ q in 𝓝[<] k, q < k ∧ D.total 2 < D.powered q 2 :=
      (show ∀ᶠ q in 𝓝[<] k, q < k from self_mem_nhdsWithin).and (((powered_cont D (by norm_num) hs).mono_left nhdsWithin_le_nhds).eventually (lt_mem_nhds h2))
    obtain ⟨q, hq, hq2⟩ := near.exists
    have q0 := hq.trans_le hk
    exact some_flat D q0 ((flat_lim D q0 le_rfl fun i => (h.1 i).anti hq.le).eventually (gt_mem_nhds (powered_below D h.1 hq h.2.le)))
      ((flat_lim D q0 (by norm_num) fun i => (hs i).anti hq.le).eventually (lt_mem_nhds hq2)) (all_shapes D h hk)
  · have fin := finite_ends D h.1 hk.le
    have slow : ∀ j, 1 ≤ j → Tendsto (fun c => D.under (rate c k) j) (𝓝[>] 0) (𝓝 (D.powered k j)) := fun j hj => by
      rw [powered_eq D j hk]
      refine tendsto_finsetSum _ fun i _ => Tendsto.const_mul _ ?_
      have hl := D.lt i
      obtain ⟨b, hb⟩ := WithTop.ne_top_iff_exists.mp (fin i)
      rw [← hb] at hl ⊢
      exact mean_slow hk (D.start i) (WithTop.coe_lt_coe.mp hl) hj
    obtain ⟨c₀, q2, c0⟩ := (((slow 2 (by norm_num)).eventually (lt_mem_nhds h2)).and self_mem_nhdsWithin).exists
    have c0 : 0 < c₀ := c0
    have q1 : D.under (rate c₀ k) 1 < D.total 1 := by
      refine (under_falls D (half_pos c0) (half_lt_self c0) hk le_rfl).trans_le ((ge_of_tendsto (slow 1 le_rfl) ?_).trans_eq h.2)
      filter_upwards [Ioo_mem_nhdsGT (half_pos c0)] with d hd
      exact (under_falls D hd.1 hd.2 hk le_rfl).le
    have move : ∀ j, 1 ≤ j → Tendsto (fun β => D.under (rate c₀ β) j) (𝓝[>] k) (𝓝 (D.under (rate c₀ k) j)) := fun j hj =>
      under_cont D c0 hk hj tendsto_const_nhds (tendsto_id.mono_left nhdsWithin_le_nhds)
    obtain ⟨β, ⟨r1, r2⟩, hβ⟩ := ((((move 1 le_rfl).eventually (gt_mem_nhds q1)).and ((move 2 (by norm_num)).eventually (lt_mem_nhds q2))).and self_mem_nhdsWithin).exists
    have hβ : k < β := hβ
    have b0 := hk.trans hβ
    obtain ⟨c, hc, e⟩ := (rate_iff D b0).mpr (Or.inr (by rw [← powered_eq D 1 b0]; exact powered_above D (fun i q => absurd q (fin i)) hβ h.2.ge))
    have l : c < c₀ := by
      by_contra q
      rcases (not_lt.mp q).eq_or_lt with e' | l
      · rw [e', e] at r1; exact lt_irrefl _ r1
      · have := under_falls D c0 l b0 le_rfl (k := 1); rw [e] at this; exact lt_asymm this r1
    exact ⟨c, β, hc, b0, e, r2.trans (under_falls D hc l b0 (by norm_num))⟩

/-- **Theorem 38, part 1, an infinite `W`**: the same without a condition on the mean square, if the power law with the mean of the ages has an infinite mean square in a window
`(a, ∞)` with `a > 0`, or has an exponent above `-2 / e` and some window is `(0, ∞)`. -/
theorem solves_infinite (hg : ¬D.Gathered) (h : D.IsPower k) (hs : ∃ i, D.b i = ⊤ ∧ ((0 < D.a i ∧ -2 ≤ k) ∨ (D.a i = 0 ∧ -(2 / exp 1) < k))) :
    ∃ α β, 0 < α ∧ 0 < β ∧ D.Solves α β := by
  obtain ⟨c₁, β₁, hc₁, hβ₁, e₁, s₁⟩ := some_steep D hg
  obtain ⟨i, hi, hs⟩ := hs
  have k0 : k < 0 := (h.1 i).neg (D.start i) hi
  suffices ∃ q < k, ∀ᶠ n in atTop, D.total 2 < D.flat q 2 n by
    obtain ⟨q, hq, hq2⟩ := this
    have q0 := hq.trans k0
    obtain ⟨c, β, hc, hβ, e, s⟩ := some_flat D q0 ((flat_lim D q0 le_rfl fun i => (h.1 i).anti hq.le).eventually (gt_mem_nhds (powered_below D h.1 hq h.2.le))) hq2 (Or.inl ⟨i, hi⟩)
    exact some_between D hc hβ hc₁ hβ₁ e e₁ s.le s₁.le
  have up : ∀ q < 0, (∀ᶠ n : ℕ in atTop, D.total 2 / D.n i < meanPower (rate (1 - q * (n + 1)) (1 / (n + 1))) 2 (D.a i) (D.b i)) → ∀ᶠ n in atTop, D.total 2 < D.flat q 2 n :=
    fun q hq h => by
      filter_upwards [h] with n hn
      rw [div_lt_iff₀' (D.weight i)] at hn
      exact hn.trans_le (unit_le D (flat_rate hq n) (by positivity) 2 i)
  rcases hs with ⟨ha, hk⟩ | ⟨ha, hk⟩
  · obtain ⟨q, hq, hq2⟩ := square_large ha (D.total 2 / D.n i)
    exact ⟨q, hq.trans_le hk, up q (by linarith) (by rw [hi]; exact hq2)⟩
  · obtain ⟨q, hq1, hq2⟩ := exists_between hk
    refine ⟨q, hq2, up q (hq2.trans k0) ?_⟩
    rw [hi, ha]
    exact (whole_to_top (hq2.trans k0) (by exact_mod_cast hq1)).eventually_gt_atTop _

/-- **Theorem 38, part 1, no power law**: the same if some windows are `(0, ∞)`, the others all have an end, and the power law with `k = -1 / e` has in these others, added up over all
the units, a mean of at most that of the ages. -/
theorem solves_no_power (hg : ¬D.Gathered) (h0 : ∃ i, D.a i = 0 ∧ D.b i = ⊤) (h1 : ∀ i, D.b i = ⊤ → D.a i = 0) (h2 : D.powered (-(1 / exp 1)) 1 ≤ D.total 1) :
    ∃ α β, 0 < α ∧ 0 < β ∧ D.Solves α β := by
  obtain ⟨c₁, β₁, hc₁, hβ₁, e₁, s₁⟩ := some_steep D hg
  obtain ⟨i, ha, hi⟩ := h0
  have e0 : 0 < 1 / exp 1 := by positivity
  obtain ⟨q, q1, q2⟩ := exists_between (show -(2 / exp 1) < -(1 / exp 1) by rw [show 2 / exp 1 = 1 / exp 1 + 1 / exp 1 by ring]; linarith)
  have q0 : q < 0 := by linarith
  have pl : ∀ i, Placed q 1 (D.a i) (D.b i) := fun i t => ⟨fun p => absurd (h1 i t) p.ne', fun _ => by exact_mod_cast q2⟩
  have low : D.powered q 1 < D.total 1 := by
    by_cases hs : ∃ i, 0 < D.a i
    · obtain ⟨j, hj⟩ := hs
      refine lt_of_lt_of_le (Finset.sum_lt_sum (fun i _ => ?_) ⟨j, Finset.mem_univ j, ?_⟩) h2
      · rcases (D.start i).eq_or_lt with e | l
        · rw [← e, powerMean_zero q0.le, powerMean_zero (by linarith)]
        · exact mul_le_mul_of_nonneg_left (powerMean_mono le_rfl (D.start i) (D.lt i) (fun t => absurd (h1 i t) l.ne') q2.le) (D.weight i).le
      · exact mul_lt_mul_of_pos_left (powerMean_lt le_rfl (D.start j) (D.lt j) (fun t => absurd (h1 j t) hj.ne') q2 (Or.inl hj)) (D.weight j)
    · rw [powered_zero D hs q0.le]; exact total_pos D
  have big : ∀ᶠ n in atTop, D.total 2 < D.flat q 2 n := by
    have t := (whole_to_top (j := 2) q0 (by exact_mod_cast q1)).eventually_gt_atTop (D.total 2 / D.n i)
    filter_upwards [t] with n hn
    rw [div_lt_iff₀' (D.weight i)] at hn
    have := unit_le D (flat_rate q0 n) (show (0 : ℝ) < 1 / ((n : ℝ) + 1) by positivity) 2 i
    rw [ha, hi] at this
    exact hn.trans_le this
  obtain ⟨c, β, hc, hβ, e, s⟩ := some_flat D q0 ((flat_lim D q0 le_rfl pl).eventually (gt_mem_nhds low)) big (Or.inl ⟨i, hi⟩)
  exact some_between D hc hβ hc₁ hβ₁ e e₁ s.le s₁.le

/-- **Theorem 38, part 2**: if the windows have an order, and the mean square of the ages is not below that of the power law with their mean, no Weibull solves both equations. -/
theorem none_above (ho : D.InOrder) (h : D.IsPower k) (hs : D.SquareFinite k) (h2 : D.powered k 2 ≤ D.total 2) : ¬∃ α β, 0 < α ∧ 0 < β ∧ D.Solves α β := by
  rintro ⟨α, β, hα, hβ, h1, e2⟩
  obtain ⟨β', hβ', hββ, low⟩ := shapes_open D hβ ⟨α, hα, h1⟩
  obtain ⟨c', hc', e'⟩ := (holds_iff_rate D hβ').mp low
  rw [AgesInWindows.MeanHolds, under_dens D hα] at h1
  rw [under_dens D hα] at e2
  have gap := square_falls D ho hc' (rpow_pos_of_pos hα _) hβ' hββ e' h1.symm
  rw [← e2] at gap
  have gap := h2.trans_lt gap
  suffices ∃ c'' β'', 0 < c'' ∧ 0 < β'' ∧ β'' < β' ∧ D.under (rate c'' β'') 1 = D.total 1 ∧ D.under (rate c'' β'') 2 < D.under (rate c' β') 2 by
    obtain ⟨c'', β'', q1, q2, q3, q4, q5⟩ := this
    exact lt_asymm q5 (square_falls D ho q1 hc' q2 q3 q4 e')
  rcases lt_or_ge k 0 with hk | hk
  · have someA : ∃ i, 0 < D.a i := by
      by_contra q
      have := h.2
      rw [powered_zero D q hk.le] at this
      exact (total_pos D).ne this
    have near : ∀ᶠ q in 𝓝[>] k, ((k < q ∧ q < 0) ∧ (∀ i, Placed q 1 (D.a i) (D.b i)) ∧ ∀ i, Placed q 2 (D.a i) (D.b i)) ∧ D.powered q 2 < D.under (rate c' β') 2 := by
      have a1 : ∀ᶠ q in 𝓝[>] k, ∀ i, Placed q 1 (D.a i) (D.b i) := (eventually_all.mpr fun i => (h.1 i).near (D.start i)).filter_mono nhdsWithin_le_nhds
      have a2 : ∀ᶠ q in 𝓝[>] k, ∀ i, Placed q 2 (D.a i) (D.b i) := (eventually_all.mpr fun i => (hs i).near (D.start i)).filter_mono nhdsWithin_le_nhds
      exact ((show ∀ᶠ q in 𝓝[>] k, k < q ∧ q < 0 from Ioo_mem_nhdsGT hk).and (a1.and a2)).and (((powered_cont D (by norm_num) hs).mono_left nhdsWithin_le_nhds).eventually (gt_mem_nhds gap))
    obtain ⟨q, ⟨⟨hq, q0⟩, p1, p2⟩, hq2⟩ := near.exists
    have up := powered_lt D le_rfl p1 hq (Or.inl someA)
    rw [h.2] at up
    obtain ⟨n, ⟨r1, r2⟩, r3⟩ := ((((flat_lim D q0 le_rfl p1).eventually (lt_mem_nhds up)).and ((flat_lim D q0 (by norm_num) p2).eventually (gt_mem_nhds hq2))).and
      (tendsto_one_div_add_atTop_nhds_zero_nat.eventually (gt_mem_nhds hβ'))).exists
    have hβn : (0 : ℝ) < 1 / ((n : ℝ) + 1) := by positivity
    have hc := flat_rate q0 n
    obtain ⟨c, l, e⟩ := rate_of_above D hc hβn r1
    exact ⟨c, _, hc.trans l, hβn, r3, e, (under_falls D hc l hβn (by norm_num)).trans r2⟩
  · have fin := finite_ends D h.1 hk
    have kβ : k < β' := by
      by_contra q
      have up := ((rate_iff D hβ').mp ⟨c', hc', e'⟩).resolve_left fun ⟨i, hi⟩ => fin i hi
      rw [← powered_eq D 1 hβ', ← h.2] at up
      rcases (not_lt.mp q).eq_or_lt with e | l
      · rw [e] at up; exact lt_irrefl _ up
      · exact lt_asymm up (powered_lt D le_rfl h.1 l (Or.inr (hβ'.trans l)))
    obtain ⟨q, r1, r2⟩ := ((((powered_cont D (by norm_num) hs).mono_left (nhdsWithin_le_nhds (s := Ioi k))).eventually (gt_mem_nhds gap)).and (Ioo_mem_nhdsGT kβ)).exists
    have q0 := hk.trans_lt r2.1
    obtain ⟨c, hc, e⟩ := (rate_iff D q0).mpr (Or.inr (by rw [← powered_eq D 1 q0]; exact powered_above D (fun i t => absurd t (fin i)) r2.1 h.2.ge))
    refine ⟨c, q, hc, q0, r2.2, e, lt_trans ?_ r1⟩
    refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => mul_lt_mul_of_pos_left ?_ (D.weight i)
    rw [powerMean_of (Or.inr q0)]
    have hl := D.lt i
    obtain ⟨b, hb⟩ := WithTop.ne_top_iff_exists.mp (fin i)
    rw [← hb] at hl ⊢
    exact mean_lt_power hc q0 (D.start i) (WithTop.coe_lt_coe.mp hl) (by norm_num)

end Surpyval.MeasureWindowMomentsExist

#print axioms Surpyval.MeasureWindowMomentsExist.solves_below
#print axioms Surpyval.MeasureWindowMomentsExist.solves_infinite
#print axioms Surpyval.MeasureWindowMomentsExist.solves_no_power
#print axioms Surpyval.MeasureWindowMomentsExist.none_above
