import SurpyvalProofs.MeasureWindowMomentsEdge

/-!
# Fitting a Weibull by its moments to ages seen through windows: when there is an answer

Theorem 38 of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MOM"`), put together, and the set of the shapes of Theorem 37. The data and the equations are
those of `MeasureWindowMoments.lean`, `Gathered` is from `MeasureWindowMomentsSteep.lean`, and `IsPower` and `SquareFinite` are from `MeasureWindowMomentsExist.lean`. `BelowW` says that
the mean square of the ages is below `W`: for each power law with their mean (`IsPower k`) whose mean square is finite (`SquareFinite k`) it is below that mean square. So it holds if
there is no such power law, or if its mean square is infinite.

* `power_finite`, `power_late`, `power_whole`: when there is a power law with the mean of the ages, and that it is then the only one. If all windows have an end there is one if some unit
  failed before the end of its window; if some window `(a, ∞)` has `a > 0` there is one; and if some windows are `(0, ∞)` and the others have an end there is one exactly if the power
  law with `k = -1 / e` has in these others, added up, more than the sum of the ages.
* `shapes_exactly`: with an end to every window, no shape has a scale with the equation of the mean if every unit failed at the end of its window; else those shapes have one that are
  above the exponent of that power law. (If some window has no end all shapes have one, by `shape_held` in `MeasureWindowMoments.lean`.)
* `solves_if` (Theorem 38, part 1): if not every unit failed at the last age or at the end of its window, and `BelowW`, some Weibull solves both equations. The windows can be any.
* `answer` (Theorem 38): if of any two windows one starts no later and ends no later than the other, some Weibull solves both equations exactly if both of these hold.
* `one_window`: the same for one window `(a, b]` that all units share, by the mean of the ages and that of their squares.
* `late_entry`: with the window `(a, ∞)`, `a ≥ 0`, for all units, some Weibull solves both equations exactly if the ages are not all the same and `m ≥ 2 a` or
  `m₂ < a² m / (2 a - m)`.
* `common_end`: with the window `(0, b]` for all units, exactly if the ages are not all the same and `m₂ < b² m / (2 b - m)`.

By `one_answer` in `MeasureWindowMoments.lean` the answer is the only one wherever the windows have an order, as they do in the last three.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureWindowMomentsAnswer

open MeasureWindowMeans MeasureWindowWeibull MeasureWindowMomentsLimits MeasureWindowPowerLaws MeasureWindowMoments MeasureWindowMomentsEnds MeasureWindowMomentsSteep
  MeasureWindowMomentsFlat MeasureWindowMomentsExist MeasureWindowMomentsEdge

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The power law with the mean of the ages -/

/-- In any window from `a` the mean of a power law with an exponent `k < -1` is at most that in `(a, ∞)`. -/
lemma power_low {k a : ℝ} {b : WithTop ℝ} (hk : k < -1) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) : powerMean k 1 a b ≤ a * (k / (k + 1)) := by
  rcases h0.eq_or_lt with e | ha
  · rw [← e, powerMean_zero (by linarith), zero_mul]
  have tail := meanPower_tail (k := k) (j := 1) ha (by push_cast; linarith)
  simp only [pow_one, Nat.cast_one] at tail
  rw [powerMean_of (Or.inl ha)]
  set t := a * (k / (k + 1)) with ht
  have i0 : IntegrableOn (fun x : ℝ => x ^ (k - 1)) (Ioi a) := integrableOn_Ioi_rpow_of_lt (by linarith) ha
  have i1 : IntegrableOn (fun x : ℝ => x ^ 1 * x ^ (k - 1)) (Ioi a) := by
    refine (integrableOn_Ioi_rpow_of_lt (show k < -1 from hk) ha).congr_fun (fun x hx => ?_) measurableSet_Ioi
    have : x ^ k = x ^ 1 * x ^ (k - 1) := by rw [rpow_sub_one (ha.trans hx).ne', pow_one, mul_div_cancel₀ _ (ha.trans hx).ne']
    exact this
  have sub : window a b ⊆ Ioi a := fun x hx => hx.1
  have pos : ∀ S : Set ℝ, MeasurableSet S → S ⊆ Ioi a → 0 < volume S → 0 < ∫ x in S, x ^ (k - 1) := fun S hS hs hv => by
    have p : ∀ x ∈ S, 0 < x ^ (k - 1) := fun x hx => rpow_pos_of_pos (ha.trans (hs hx)) _
    rw [setIntegral_pos_iff_support_of_nonneg_ae ((ae_restrict_iff' hS).mpr (Eventually.of_forall fun x hx => (p x hx).le)) (i0.mono_set hs)]
    exact hv.trans_le (measure_mono fun x hx => ⟨(p x hx).ne', hx⟩)
  have H0 : 0 < ∫ x in window a b, x ^ (k - 1) := by
    refine pos _ (window_meas _ _) sub ?_
    obtain ⟨d, h1, h2⟩ := exists_between hl
    lift d to ℝ using (h2.trans_le le_top).ne
    refine lt_of_lt_of_le ?_ (measure_mono (s := Ioo a d) fun x hx => ⟨hx.1, ((WithTop.coe_lt_coe.mpr hx.2).trans h2).le⟩)
    rw [Real.volume_Ioo]; exact ENNReal.ofReal_pos.mpr (sub_pos.mpr (WithTop.coe_lt_coe.mp h1))
  have T0 : 0 < ∫ x in Ioi a, x ^ (k - 1) := pos _ measurableSet_Ioi subset_rfl (by simp)
  rw [meanPower, window_top, div_eq_iff T0.ne'] at tail
  simp only [pow_one] at tail
  have whole : ∫ x in Ioi a, (x ^ 1 * x ^ (k - 1) - t * x ^ (k - 1)) = 0 := by
    rw [integral_sub i1 (i0.const_mul t), integral_const_mul]; simp only [pow_one]; rw [tail, sub_self]
  have ii : IntegrableOn (fun x : ℝ => x ^ 1 * x ^ (k - 1) - t * x ^ (k - 1)) (Ioi a) := i1.sub (i0.const_mul t)
  have key : ∫ x in window a b, (x ^ 1 * x ^ (k - 1) - t * x ^ (k - 1)) ≤ 0 := by
    by_cases q : b ≤ (t : WithTop ℝ)
    · refine setIntegral_nonpos (window_meas _ _) fun x hx => ?_
      have : x ≤ t := WithTop.coe_le_coe.mp (hx.2.trans q)
      rw [← sub_mul, pow_one]
      exact mul_nonpos_of_nonpos_of_nonneg (by linarith) (rpow_pos_of_pos (ha.trans hx.1) _).le
    · have s := setIntegral_sdiff (window_meas a b) ii sub
      have : 0 ≤ ∫ x in Ioi a \ window a b, (x ^ 1 * x ^ (k - 1) - t * x ^ (k - 1)) := by
        refine setIntegral_nonneg (measurableSet_Ioi.diff (window_meas a b)) fun x hx => ?_
        have h1 : ¬(x : WithTop ℝ) ≤ b := fun h => hx.2 ⟨hx.1, h⟩
        have : t < x := WithTop.coe_lt_coe.mp ((not_le.mp q).trans (not_le.mp h1))
        rw [← sub_mul, pow_one]
        exact mul_nonneg (by linarith) (rpow_pos_of_pos (ha.trans hx.1) _).le
      linarith
  rw [integral_sub (i1.mono_set sub) ((i0.mono_set sub).const_mul t), integral_const_mul] at key
  rw [meanPower, div_le_iff₀ H0]; linarith

variable {ι : Type*} [Fintype ι] [Nonempty ι] (D : AgesInWindows ι) {k : ℝ}

/-- The sum of the weights. -/
def _root_.Surpyval.MeasureWindowMoments.AgesInWindows.size (D : AgesInWindows ι) : ℝ := ∑ i, D.n i

lemma size_pos : 0 < D.size := Finset.sum_pos (fun i _ => D.weight i) Finset.univ_nonempty

/-- Low exponents give a mean below that of the ages. -/
lemma some_low (K : ℝ) : ∃ k < K, D.powered k 1 < D.total 1 := by
  have lim : Tendsto (fun k : ℝ => (∑ i, D.n i * D.a i) * (1 / (1 + k⁻¹))) atBot (𝓝 ((∑ i, D.n i * D.a i) * (1 / (1 + 0)))) :=
    (tendsto_const_nhds.div (tendsto_inv_atBot_zero.const_add 1) (by norm_num)).const_mul _
  have lt : (∑ i, D.n i * D.a i) * (1 / (1 + 0)) < D.total 1 := by
    rw [add_zero, div_one, mul_one]
    exact Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => by rw [pow_one]; exact mul_lt_mul_of_pos_left (D.after i) (D.weight i)
  obtain ⟨k, ⟨h1, h2⟩, h3⟩ := (((lim.eventually (gt_mem_nhds lt)).and (eventually_lt_atBot K)).and (eventually_lt_atBot (-1))).exists
  refine ⟨k, h2, lt_of_le_of_lt ?_ h1⟩
  rw [AgesInWindows.powered, Finset.sum_mul]
  refine Finset.sum_le_sum fun i _ => ?_
  have e : 1 / (1 + k⁻¹) = k / (k + 1) := by
    have : k ≠ 0 := by linarith
    have : k + 1 ≠ 0 := by linarith
    have : 1 + k⁻¹ ≠ 0 := by rw [show 1 + k⁻¹ = (k + 1) / k by field_simp]; positivity
    field_simp
  rw [e, mul_assoc]
  exact mul_le_mul_of_nonneg_left (power_low h3 (D.start i) (D.lt i)) (D.weight i).le

/-- Between an exponent with a mean below that of the ages and one with a mean above there is one with their mean. -/
lemma power_mean_between {k₂ : ℝ} (h : ∀ i, Placed k₂ 1 (D.a i) (D.b i)) (h2 : D.total 1 ≤ D.powered k₂ 1) : ∃ k, D.IsPower k := by
  obtain ⟨k₁, hk, h1⟩ := some_low D k₂
  have c : ContinuousOn (fun q => D.powered q 1) (Icc k₁ k₂) := fun q hq => (powered_cont D le_rfl fun i => (h i).anti hq.2).mono_left nhdsWithin_le_nhds
  obtain ⟨q, hq, e⟩ := intermediate_value_Icc hk.le c ⟨h1.le, h2⟩
  exact ⟨q, fun i => (h i).anti hq.2, e⟩

/-- If all windows have an end and not every unit failed there, high exponents give a mean above that of the ages. -/
lemma some_high (hb : ∀ i, D.b i ≠ ⊤) (hx : ∃ i, (D.x i : WithTop ℝ) ≠ D.b i) : ∃ β, 0 < β ∧ D.total 1 < D.powered β 1 := by
  choose e he using fun i => WithTop.ne_top_iff_exists.mp (hb i)
  have xe : ∀ i, D.x i ≤ e i := fun i => WithTop.coe_le_coe.mp (by rw [he]; exact D.before i)
  have e0 : ∀ i, 0 < e i := fun i => ((D.start i).trans_lt (D.after i)).trans_le (xe i)
  set α := ∑ i, e i with hα
  have α0 : 0 < α := Finset.sum_pos (fun i _ => e0 i) Finset.univ_nonempty
  have st : ∀ i, stay α (D.a i) (D.b i) = e i := fun i => by
    rw [← he, stay_coe]
    exact min_eq_right ((Finset.single_le_sum (f := e) (fun i _ => (e0 i).le) (Finset.mem_univ i)).trans (le_max_left _ _))
  have lim : Tendsto (fun β => D.under (rate (α ^ (-β)) β) 1) atTop (𝓝 (∑ i, D.n i * e i)) := by
    refine tendsto_finsetSum _ fun i _ => Tendsto.const_mul _ ?_
    have := mean_steep α0 (D.start i) (D.lt i) (le_refl 1)
    rwa [st, pow_one] at this
  have lt : D.total 1 < ∑ i, D.n i * e i := by
    obtain ⟨i, hi⟩ := hx
    refine Finset.sum_lt_sum (fun i _ => by rw [pow_one]; exact mul_le_mul_of_nonneg_left (xe i) (D.weight i).le) ⟨i, Finset.mem_univ i, ?_⟩
    rw [pow_one]
    exact mul_lt_mul_of_pos_left (lt_of_le_of_ne (xe i) fun q => hi (by rw [q, he])) (D.weight i)
  obtain ⟨β, h1, hβ⟩ := ((lim.eventually (lt_mem_nhds lt)).and (eventually_gt_atTop 0)).exists
  refine ⟨β, hβ, h1.trans ?_⟩
  refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => mul_lt_mul_of_pos_left ?_ (D.weight i)
  have hl := D.lt i
  rw [powerMean_of (Or.inr hβ)]
  rw [← he] at hl ⊢
  exact mean_lt_power (rpow_pos_of_pos α0 _) hβ (D.start i) (WithTop.coe_lt_coe.mp hl) le_rfl

/-- **The power law with the mean of the ages**, when all windows have an end: there is exactly one if some unit failed before the end of its window. -/
theorem power_finite (hb : ∀ i, D.b i ≠ ⊤) (hx : ∃ i, (D.x i : WithTop ℝ) ≠ D.b i) : ∃! k, D.IsPower k := by
  obtain ⟨β, _, h⟩ := some_high D hb hx
  obtain ⟨k, hk⟩ := power_mean_between D (fun i q => absurd q (hb i)) h.le
  exact ⟨k, hk, fun q hq => one_power D hq hk⟩

/-- **The power law with the mean of the ages**, when a window `(a, ∞)` has `a > 0`: there is exactly one. -/
theorem power_late (h : ∃ i, D.b i = ⊤ ∧ 0 < D.a i) : ∃! k, D.IsPower k := by
  obtain ⟨i, hi, ha⟩ := h
  have e0 := exp_pos 1
  have e1 : 1 / exp 1 < 1 := (div_lt_one e0).mpr (by linarith [add_one_lt_exp (x := (1 : ℝ)) one_ne_zero])
  have t0 := total_pos D
  have n0 := D.weight i
  set d := D.n i * D.a i / D.total 1 with hd
  have d0 : 0 < d := by positivity
  have pl : ∀ l, Placed (-1 - d) 1 (D.a l) (D.b l) := fun l _ => ⟨fun _ => by push_cast; linarith, fun _ => by push_cast; linarith⟩
  have big : D.total 1 ≤ D.powered (-1 - d) 1 := by
    have s : D.n i * powerMean (-1 - d) 1 (D.a i) (D.b i) ≤ D.powered (-1 - d) 1 :=
      Finset.single_le_sum (f := fun i => D.n i * powerMean (-1 - d) 1 (D.a i) (D.b i)) (fun l _ => mul_nonneg (D.weight l).le (by
        rw [powerMean]; split_ifs
        · exact le_rfl
        · exact div_nonneg (setIntegral_nonneg (window_meas _ _) fun x hx => mul_nonneg (pow_nonneg ((D.start l).trans hx.1.le) _) (rpow_nonneg ((D.start l).trans hx.1.le) _))
            (setIntegral_nonneg (window_meas _ _) fun x hx => rpow_nonneg ((D.start l).trans hx.1.le) _))) (Finset.mem_univ i)
    refine le_trans ?_ s
    rw [hi, powerMean_of (Or.inl ha), meanPower_tail ha (by push_cast; linarith), pow_one, Nat.cast_one, show -1 - d + 1 = -d by ring, show (-1 - d) / -d = 1 + 1 / d by field_simp; ring, hd]
    have : 0 < D.n i * D.a i := by positivity
    have e : D.n i * (D.a i * (1 + 1 / (D.n i * D.a i / D.total 1))) = D.n i * D.a i + D.total 1 := by field_simp
    rw [e]; linarith
  obtain ⟨k, hk⟩ := power_mean_between D pl big
  exact ⟨k, hk, fun q hq => one_power D hq hk⟩

/-- **The power law with the mean of the ages**, when some windows are `(0, ∞)` and the others have an end: there is exactly one if the power law with `k = -1 / e` has in these
others, added up over all the units, a mean above that of the ages, and else none. -/
theorem power_whole (h0 : ∃ i, D.b i = ⊤) (h1 : ∀ i, D.b i = ⊤ → D.a i = 0) : ((∃! k, D.IsPower k) ↔ D.total 1 < D.powered (-(1 / exp 1)) 1) ∧
    ((∃ k, D.IsPower k) ↔ D.total 1 < D.powered (-(1 / exp 1)) 1) := by
  have e0 : 0 < 1 / exp 1 := by positivity
  have up : (∃ k, D.IsPower k) → D.total 1 < D.powered (-(1 / exp 1)) 1 := fun ⟨k, hk⟩ => by
    obtain ⟨i, hi⟩ := h0
    have kl : k < -(1 / exp 1) := by have := (hk.1 i hi).2 (h1 i hi); exact_mod_cast this
    have some : ∃ i, 0 < D.a i := by
      by_contra q
      have := hk.2
      rw [powered_zero D q (by linarith)] at this
      exact (total_pos D).ne this
    obtain ⟨j, hj⟩ := some
    rw [← hk.2]
    refine Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left ?_ (D.weight i).le) ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left ?_ (D.weight j)⟩
    · rcases (D.start i).eq_or_lt with e | l
      · rw [← e, powerMean_zero (by linarith), powerMean_zero (by linarith)]
      · exact powerMean_mono le_rfl (D.start i) (D.lt i) (fun t => absurd (h1 i t) l.ne') kl.le
    · exact powerMean_lt le_rfl (D.start j) (D.lt j) (fun t => absurd (h1 j t) hj.ne') kl (Or.inl hj)
  have down : D.total 1 < D.powered (-(1 / exp 1)) 1 → ∃ k, D.IsPower k := fun h => by
    have c : Tendsto (fun q => D.powered q 1) (𝓝[<] (-(1 / exp 1))) (𝓝 (D.powered (-(1 / exp 1)) 1)) := by
      refine tendsto_finsetSum _ fun i _ => Tendsto.const_mul _ ?_
      by_cases t : D.b i = ⊤
      · rw [h1 i t, powerMean_zero (by linarith)]
        refine tendsto_const_nhds.congr' ?_
        filter_upwards [self_mem_nhdsWithin] with q hq
        have hq : q < -(1 / exp 1) := hq
        rw [powerMean_zero (by linarith)]
      · exact (powerMean_cont le_rfl (D.start i) (D.lt i) fun q => absurd q t).mono_left nhdsWithin_le_nhds
    obtain ⟨q, hq, hq'⟩ := ((c.eventually (lt_mem_nhds h)).and self_mem_nhdsWithin).exists
    have hq' : q < -(1 / exp 1) := hq'
    exact power_mean_between D (fun i t => ⟨fun p => absurd (h1 i t) p.ne', fun _ => by exact_mod_cast hq'⟩) hq.le
  exact ⟨⟨fun h => up h.exists, fun h => by obtain ⟨k, hk⟩ := down h; exact ⟨k, hk, fun q hq => one_power D hq hk⟩⟩, up, down⟩

/-! ## The shapes with a scale -/

/-- **Theorem 37, the set of the shapes**, when all windows have an end: if every unit failed there, no shape has a scale; else those above the exponent of the power law with the
mean of the ages. -/
theorem shapes_exactly (hb : ∀ i, D.b i ≠ ⊤) :
    ((∀ i, (D.x i : WithTop ℝ) = D.b i) → ∀ β, 0 < β → ¬∃ α, 0 < α ∧ D.MeanHolds α β) ∧
      ((∃ i, (D.x i : WithTop ℝ) ≠ D.b i) → ∃ k, D.IsPower k ∧ ∀ β, 0 < β → ((∃ α, 0 < α ∧ D.MeanHolds α β) ↔ k < β)) := by
  constructor
  · rintro h β hβ ⟨α, hα, e⟩
    rw [AgesInWindows.MeanHolds, under_dens D hα] at e
    have hc := rpow_pos_of_pos hα (-β)
    obtain ⟨c, h1, h2⟩ := exists_between hc
    have up : D.under (rate c β) 1 ≤ D.total 1 := Finset.sum_le_sum fun i _ => by
      rw [pow_one]
      refine mul_le_mul_of_nonneg_left (WithTop.coe_le_coe.mp ?_) (D.weight i).le
      rw [h i]; exact (mean_inside h1 hβ (D.start i) (D.lt i)).1
    have := under_falls D h1 h2 hβ (le_refl 1)
    linarith
  · intro hx
    obtain ⟨k, hk, -⟩ := power_finite D hb hx
    refine ⟨k, hk, fun β hβ => ?_⟩
    rw [holds_iff_rate D hβ, rate_iff D hβ, ← powered_eq D 1 hβ]
    have pl : ∀ q i, Placed q 1 (D.a i) (D.b i) := fun q i t => absurd t (hb i)
    constructor
    · rintro (⟨i, hi⟩ | h)
      · exact absurd hi (hb i)
      · by_contra q
        rcases (not_lt.mp q).eq_or_lt with e | l
        · rw [e, hk.2] at h; exact lt_irrefl _ h
        · exact lt_asymm h (powered_below D (pl k) l hk.2.le)
    · exact fun h => Or.inr (powered_above D (pl β) h hk.2.ge)

/-! ## The answer -/

/-- The mean square of the ages is below `W`: below that of the power law with their mean, where there is one and its mean square is finite. -/
def _root_.Surpyval.MeasureWindowMoments.AgesInWindows.BelowW (D : AgesInWindows ι) : Prop := ∀ k, D.IsPower k → D.SquareFinite k → D.total 2 < D.powered k 2

/-- **Theorem 38, part 1**: if not every unit failed at the last age or at the end of its window, and the mean square of the ages is below `W`, some Weibull solves both equations. The
windows can be any. -/
theorem solves_if (hg : ¬D.Gathered) (h : D.BelowW) : ∃ α β, 0 < α ∧ 0 < β ∧ D.Solves α β := by
  by_cases hp : ∃ k, D.IsPower k
  · obtain ⟨k, hk⟩ := hp
    by_cases hs : D.SquareFinite k
    · exact solves_below D hg hk hs (h k hk hs)
    · rw [AgesInWindows.SquareFinite, not_forall] at hs
      obtain ⟨i, hi⟩ := hs
      rw [Placed, Classical.not_imp] at hi
      obtain ⟨t, hi⟩ := hi
      rcases (D.start i).eq_or_lt with ha | ha
      · have q : -(2 / exp 1) ≤ k := by
          by_contra q
          exact hi ⟨fun p => absurd ha p.ne, fun _ => by exact_mod_cast not_le.mp q⟩
        rcases q.eq_or_lt with e | l
        · rw [← e] at hk; exact solves_edge D hg hk ⟨i, ha.symm, t⟩
        · exact solves_infinite D hg hk ⟨i, t, Or.inr ⟨ha.symm, l⟩⟩
      · refine solves_infinite D hg hk ⟨i, t, Or.inl ⟨ha, ?_⟩⟩
        by_contra q
        exact hi ⟨fun _ => by push_cast; linarith, fun p => absurd p ha.ne'⟩
  · have hx : ∃ i, (D.x i : WithTop ℝ) ≠ D.b i := by
      by_contra q
      exact hg fun i => Or.inl (not_not.mp fun r => q ⟨i, r⟩)
    have ht : ∃ i, D.b i = ⊤ := by
      by_contra q
      exact hp (power_finite D (fun i r => q ⟨i, r⟩) hx).exists
    have h1 : ∀ i, D.b i = ⊤ → D.a i = 0 := fun i t => by
      by_contra q
      exact hp (power_late D ⟨i, t, lt_of_le_of_ne (D.start i) (Ne.symm q)⟩).exists
    obtain ⟨i, t⟩ := ht
    exact solves_no_power D hg ⟨i, h1 i t, t⟩ h1 (not_lt.mp fun q => hp ((power_whole D ⟨i, t⟩ h1).2.mpr q))

/-- **Theorem 38**: if the windows have an order, some Weibull solves both equations exactly when not every unit failed at the last age or at the end of its window and the mean square of
the ages is below `W`. -/
theorem answer (ho : D.InOrder) : (∃ α β, 0 < α ∧ 0 < β ∧ D.Solves α β) ↔ ¬D.Gathered ∧ D.BelowW := by
  refine ⟨fun h => ⟨fun g => none_if_gathered D g h, fun k hk hs => ?_⟩, fun h => solves_if D h.1 h.2⟩
  by_contra q
  exact none_above D ho hk hs (not_lt.mp q) h

/-! ## The same window for all units -/

/-- The mean of the powers of the ages, with the weights. -/
noncomputable def _root_.Surpyval.MeasureWindowMoments.AgesInWindows.mean (D : AgesInWindows ι) (j : ℕ) : ℝ := D.total j / D.size

lemma total_mean (j : ℕ) : D.total j = D.size * D.mean j := by rw [AgesInWindows.mean, mul_div_cancel₀ _ (size_pos D).ne']

section Same

variable {a : ℝ} {b : WithTop ℝ} (ha : ∀ i, D.a i = a) (hb : ∀ i, D.b i = b)

include ha hb

lemma same_order : D.InOrder := fun i j => Or.inl ⟨by rw [ha, ha], by rw [hb, hb]⟩

lemma same_powered (k : ℝ) (j : ℕ) : D.powered k j = D.size * powerMean k j a b := by
  rw [AgesInWindows.powered, AgesInWindows.size, Finset.sum_mul]
  exact Finset.sum_congr rfl fun i _ => by rw [ha, hb]

omit ha in
lemma same_gathered : D.Gathered ↔ ∀ i j, D.x i = D.x j := by
  constructor
  · intro h
    have top : ∀ i j, D.x j ≤ D.x i := fun i j => by
      rcases h i with q | q
      · have := D.before j; rw [hb, ← hb i, ← q] at this; exact WithTop.coe_le_coe.mp this
      · exact q j
    exact fun i j => le_antisymm (top j i) (top i j)
  · exact fun h i => Or.inr fun j => (h j i).le

lemma same_power : D.IsPower k ↔ Placed k 1 a b ∧ powerMean k 1 a b = D.mean 1 := by
  obtain ⟨i⟩ := ‹Nonempty ι›
  have : Nonempty ι := ⟨i⟩
  rw [AgesInWindows.IsPower, same_powered D ha hb, total_mean, mul_right_inj' (size_pos D).ne']
  exact and_congr_left fun _ => ⟨fun h => by have := h i; rwa [ha, hb] at this, fun h i => by rw [ha, hb]; exact h⟩

/-- **Theorem 38 for one common window**: some Weibull solves both equations exactly when the ages are not all the same and `m₂` is below the mean square of the power law with the
mean `m`, where there is one and its mean square is finite. -/
theorem one_window : (∃ α β, 0 < α ∧ 0 < β ∧ D.Solves α β) ↔
    (¬∀ i j, D.x i = D.x j) ∧ ∀ k, Placed k 1 a b → powerMean k 1 a b = D.mean 1 → Placed k 2 a b → D.mean 2 < powerMean k 2 a b := by
  rw [answer D (same_order D ha hb), same_gathered D hb]
  refine and_congr_right fun _ => forall_congr' fun k => ?_
  rw [same_power D ha hb, and_imp]
  refine imp_congr_right fun _ => imp_congr_right fun _ => ?_
  rw [same_powered D ha hb, total_mean, mul_lt_mul_iff_right₀ (size_pos D)]
  obtain ⟨i⟩ := ‹Nonempty ι›
  exact imp_congr_left ⟨fun h => by have := h i; rwa [ha, hb] at this, fun h i => by rw [ha, hb]; exact h⟩

end Same

lemma mean_above {a : ℝ} (ha : ∀ i, D.a i = a) : a < D.mean 1 := by
  rw [AgesInWindows.mean, lt_div_iff₀ (size_pos D), AgesInWindows.size, mul_comm, Finset.sum_mul]
  exact Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => by rw [pow_one, ← ha i]; exact mul_lt_mul_of_pos_left (D.after i) (D.weight i)

/-- **A common late entry**: with the window `(a, ∞)` for all units, `a ≥ 0`, some Weibull solves both equations exactly when the ages are not all the same and `m ≥ 2 a` or
`m₂ < a² m / (2 a - m)`. -/
theorem late_entry {a : ℝ} (ha : ∀ i, D.a i = a) (hb : ∀ i, D.b i = ⊤) : (∃ α β, 0 < α ∧ 0 < β ∧ D.Solves α β) ↔
    (¬∀ i j, D.x i = D.x j) ∧ (2 * a ≤ D.mean 1 ∨ D.mean 2 < a ^ 2 * D.mean 1 / (2 * a - D.mean 1)) := by
  rw [one_window D ha hb]
  refine and_congr_right fun _ => ?_
  have h0 : 0 ≤ a := by obtain ⟨i⟩ := ‹Nonempty ι›; rw [← ha i]; exact D.start i
  have hm := mean_above D ha
  set m := D.mean 1
  have m0 := h0.trans_lt hm
  constructor
  · intro h
    by_cases q : 2 * a ≤ m
    · exact Or.inl q
    · have q := not_le.mp q
      have a0 : 0 < a := by linarith
      have d0 : a - m < 0 := by linarith
      have k2 : m / (a - m) < -2 := by rw [div_lt_iff_of_neg d0]; linarith
      have d1 := d0.ne
      have e1 : m / (a - m) + 1 = a / (a - m) := by field_simp; ring
      have e2 : m / (a - m) + 2 = (2 * a - m) / (a - m) := by field_simp; ring
      have pl : Placed (m / (a - m)) 2 a ⊤ := fun _ => ⟨fun _ => by push_cast; linarith, fun p => absurd p a0.ne'⟩
      have pl1 : Placed (m / (a - m)) 1 a ⊤ := fun _ => ⟨fun _ => by push_cast; linarith, fun p => absurd p a0.ne'⟩
      have := h (m / (a - m)) pl1 (by
        rw [powerMean_of (Or.inl a0), meanPower_tail a0 (by push_cast; linarith), pow_one, Nat.cast_one, e1]
        have := d0.ne; field_simp) pl
      rw [powerMean_of (Or.inl a0), meanPower_tail a0 (by push_cast; linarith), Nat.cast_ofNat, e2, div_div_div_cancel_right₀ d0.ne, ← mul_div_assoc] at this
      exact Or.inr this
  · intro h k p1 e1 p2
    have a0 : 0 < a := by
      refine lt_of_le_of_ne h0 fun q => ?_
      rw [← q, powerMean_zero (by have := p1.neg h0 rfl; linarith)] at e1
      exact m0.ne e1
    have k1 : k + 1 < 0 := by have := (p1 rfl).1 a0; push_cast at this; exact this
    have k2 : k + 2 < 0 := by have := (p2 rfl).1 a0; push_cast at this; exact this
    rw [powerMean_of (Or.inl a0), meanPower_tail a0 (by push_cast; linarith), pow_one, Nat.cast_one] at e1
    rw [powerMean_of (Or.inl a0), meanPower_tail a0 (by push_cast; linarith), Nat.cast_ofNat]
    have d : 2 * a - m = a * ((k + 2) / (k + 1)) := by rw [← e1]; have := k1.ne; field_simp; ring
    have dp : 0 < 2 * a - m := by rw [d]; exact mul_pos a0 (div_pos_of_neg_of_neg k2 k1)
    rcases h with h | h
    · linarith
    · refine h.trans_eq ?_
      rw [d, ← e1]; have := k1.ne; have := k2.ne; have := a0.ne'; field_simp

/-- **A common end of the test**: with the window `(0, b]` for all units, some Weibull solves both equations exactly when the ages are not all the same and `m₂ < b² m / (2 b - m)`. -/
theorem common_end {b : ℝ} (ha : ∀ i, D.a i = 0) (hb : ∀ i, D.b i = b) : (∃ α β, 0 < α ∧ 0 < β ∧ D.Solves α β) ↔
    (¬∀ i j, D.x i = D.x j) ∧ D.mean 2 < b ^ 2 * D.mean 1 / (2 * b - D.mean 1) := by
  rw [one_window D ha hb]
  refine and_congr_right fun hs => ?_
  have m0 := mean_above D ha
  have xb : ∀ i, D.x i ≤ b := fun i => WithTop.coe_le_coe.mp (by rw [← hb i]; exact D.before i)
  have b0 : 0 < b := by obtain ⟨i⟩ := ‹Nonempty ι›; have := D.after i; rw [ha] at this; exact this.trans_le (xb i)
  have mb : D.mean 1 < b := by
    obtain ⟨i, hi⟩ : ∃ i, D.x i < b := by
      by_contra q
      have : ∀ i, D.x i = b := fun i => le_antisymm (xb i) (not_lt.mp fun r => q ⟨i, r⟩)
      exact hs fun i j => by rw [this, this]
    rw [AgesInWindows.mean, div_lt_iff₀ (size_pos D), AgesInWindows.size, mul_comm, Finset.sum_mul]
    exact Finset.sum_lt_sum (fun i _ => by rw [pow_one]; exact mul_le_mul_of_nonneg_left (xb i) (D.weight i).le)
      ⟨i, Finset.mem_univ i, by rw [pow_one]; exact mul_lt_mul_of_pos_left hi (D.weight i)⟩
  set m := D.mean 1
  have pl : ∀ q j, Placed q j 0 (b : WithTop ℝ) := fun q j t => absurd t (WithTop.coe_ne_top)
  constructor
  · intro h
    have d0 : 0 < b - m := by linarith
    have e1 : m / (b - m) + 1 = b / (b - m) := by field_simp; ring
    have e2 : m / (b - m) + 2 = (2 * b - m) / (b - m) := by field_simp; ring
    have k0 : 0 < m / (b - m) := by positivity
    have := h (m / (b - m)) (pl _ _) (by
      rw [powerMean_of (Or.inr k0), meanPower_start b0 k0, pow_one, Nat.cast_one, e1]; field_simp) (pl _ _)
    rw [powerMean_of (Or.inr k0), meanPower_start b0 k0, Nat.cast_ofNat, e2, div_div_div_cancel_right₀ d0.ne', ← mul_div_assoc] at this
    exact this
  · intro h k _ e1 _
    have k0 : 0 < k := by
      by_contra q
      rw [powerMean_zero (not_lt.mp q)] at e1
      exact m0.ne e1
    rw [powerMean_of (Or.inr k0), meanPower_start b0 k0, pow_one, Nat.cast_one] at e1
    rw [powerMean_of (Or.inr k0), meanPower_start b0 k0, Nat.cast_ofNat]
    have d : 2 * b - m = b * ((k + 2) / (k + 1)) := by rw [← e1]; field_simp; ring
    refine h.trans_eq ?_
    rw [d, ← e1]; field_simp

end Surpyval.MeasureWindowMomentsAnswer

#print axioms Surpyval.MeasureWindowMomentsAnswer.power_finite
#print axioms Surpyval.MeasureWindowMomentsAnswer.power_late
#print axioms Surpyval.MeasureWindowMomentsAnswer.power_whole
#print axioms Surpyval.MeasureWindowMomentsAnswer.shapes_exactly
#print axioms Surpyval.MeasureWindowMomentsAnswer.solves_if
#print axioms Surpyval.MeasureWindowMomentsAnswer.answer
#print axioms Surpyval.MeasureWindowMomentsAnswer.one_window
#print axioms Surpyval.MeasureWindowMomentsAnswer.late_entry
#print axioms Surpyval.MeasureWindowMomentsAnswer.common_end
