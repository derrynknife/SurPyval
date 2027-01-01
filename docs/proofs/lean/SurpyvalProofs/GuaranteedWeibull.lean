import SurpyvalProofs.GuaranteedRegion
import Mathlib.MeasureTheory.Integral.IntegralEqImproper
import Mathlib.MeasureTheory.Function.Floor
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.MeasureTheory.Function.SpecialFunctions.Basic

/-!
# Every kind of row of a Weibull is a unit of the guaranteed region

Theorem 2 of `docs/proofs/guaranteed_bounds.rst`. The parameters are any two numbers, the logs of the shape and of the scale. `weibullSf θ t` is the chance to outlive `t`, which may be `⊤`.

* `Watch`: a unit enters at the age `e` (0 if it was there from the start), is watched until `c`, and can only be in the data if it fails before `r` (`⊤` if there is no such end); or it is looked at now and
  then, and is found to have failed between two looks.
* `weibullRow_total`: the likelihoods of all that can be seen of such a unit add to 1, whatever the parameters.
* `guaranteed_weibull`: so the region holds for any mixture of such units.
-/

open MeasureTheory Finset ENNReal Set

namespace Surpyval

/-- The chance that a Weibull with the log shape `θ.1` and the log scale `θ.2` outlives `t`. -/
noncomputable def weibullSf (θ : ℝ × ℝ) : WithTop ℝ → ℝ
  | ⊤ => 0
  | (t : ℝ) => Real.exp (-(t / Real.exp θ.2) ^ Real.exp θ.1)

/-- Its density. -/
noncomputable def weibullPdf (θ : ℝ × ℝ) (t : ℝ) : ℝ :=
  Real.exp θ.1 / Real.exp θ.2 * (t / Real.exp θ.2) ^ (Real.exp θ.1 - 1) * Real.exp (-(t / Real.exp θ.2) ^ Real.exp θ.1)

theorem weibullPdf_pos (θ : ℝ × ℝ) {t : ℝ} (ht : 0 < t) : 0 < weibullPdf θ t := by
  unfold weibullPdf
  have := Real.rpow_pos_of_pos (div_pos ht (Real.exp_pos θ.2)) (Real.exp θ.1 - 1)
  have := Real.exp_pos θ.1
  have := Real.exp_pos θ.2
  positivity

theorem weibullSf_strict (θ : ℝ × ℝ) {s t : WithTop ℝ} (hs : 0 ≤ s) (h : s < t) : weibullSf θ t < weibullSf θ s := by
  induction s with
  | top => exact absurd h not_top_lt
  | coe s =>
    have hs' : (0 : ℝ) ≤ s := by exact_mod_cast hs
    induction t with
    | top => exact Real.exp_pos _
    | coe t =>
      have h' : s < t := by exact_mod_cast h
      refine Real.exp_lt_exp.2 (neg_lt_neg (Real.rpow_lt_rpow (div_nonneg hs' (Real.exp_pos _).le) ?_ (Real.exp_pos _)))
      exact div_lt_div_of_pos_right h' (Real.exp_pos _)

theorem weibull_deriv (θ : ℝ × ℝ) {t : ℝ} (ht : 0 < t) : HasDerivAt (fun t : ℝ => -Real.exp (-(t / Real.exp θ.2) ^ Real.exp θ.1)) (weibullPdf θ t) t := by
  have h1 : HasDerivAt (fun t : ℝ => t / Real.exp θ.2) (1 / Real.exp θ.2) t := (hasDerivAt_id t).div_const _
  have h2 := h1.rpow_const (p := Real.exp θ.1) (Or.inl (div_pos ht (Real.exp_pos θ.2)).ne')
  convert h2.neg.exp.neg using 1
  simp only [weibullPdf, Pi.neg_apply]
  ring

theorem weibull_cont (θ : ℝ × ℝ) : Continuous fun t : ℝ => -Real.exp (-(t / Real.exp θ.2) ^ Real.exp θ.1) :=
  (Real.continuous_exp.comp ((continuous_id.div_const _).rpow_const fun _ => Or.inr (Real.exp_pos _).le).neg).neg

/-- The ages between `e` and `c`. -/
def ages (e : ℝ) (c : WithTop ℝ) : Set ℝ := {y | e < y ∧ (y : WithTop ℝ) < c}

theorem ages_top (e : ℝ) : ages e ⊤ = Ioi e := by ext y; simp [ages]

theorem ages_coe (e c : ℝ) : ages e c = Ioo e c := by ext y; simp [ages]

theorem ages_measurable (e : ℝ) (c : WithTop ℝ) : MeasurableSet (ages e c) := by
  induction c with
  | top => rw [ages_top]; exact measurableSet_Ioi
  | coe c => rw [ages_coe]; exact measurableSet_Ioo

/-- The density between two ages is the chance to fail between them. -/
theorem weibull_between (θ : ℝ × ℝ) {e : ℝ} (he : 0 ≤ e) {c : WithTop ℝ} (hc : e < c) : ∫⁻ y in ages e c, ENNReal.ofReal (weibullPdf θ y) = ENNReal.ofReal (weibullSf θ e - weibullSf θ c) := by
  have pos : ∀ y ∈ Ioi e, 0 < y := fun y hy => he.trans_lt hy
  induction c with
  | top =>
    rw [ages_top]
    have lim : Filter.Tendsto (fun t : ℝ => -Real.exp (-(t / Real.exp θ.2) ^ Real.exp θ.1)) Filter.atTop (nhds 0) := by
      have h1 : Filter.Tendsto (fun t : ℝ => (t / Real.exp θ.2) ^ Real.exp θ.1) Filter.atTop Filter.atTop :=
        (tendsto_rpow_atTop (Real.exp_pos _)).comp (Filter.tendsto_id.atTop_div_const (Real.exp_pos _))
      simpa using (Real.tendsto_exp_neg_atTop_nhds_zero.comp h1).neg
    have hi := integrableOn_Ioi_deriv_of_nonneg (weibull_cont θ).continuousWithinAt (fun y hy => weibull_deriv θ (pos y hy)) (fun y hy => (weibullPdf_pos θ (pos y hy)).le) lim
    have hv := integral_Ioi_of_hasDerivAt_of_nonneg (weibull_cont θ).continuousWithinAt (fun y hy => weibull_deriv θ (pos y hy)) (fun y hy => (weibullPdf_pos θ (pos y hy)).le) lim
    rw [← ofReal_integral_eq_lintegral_ofReal hi ((ae_restrict_iff' measurableSet_Ioi).2 (Filter.Eventually.of_forall fun y hy => (weibullPdf_pos θ (pos y hy)).le)), hv]
    simp [weibullSf]
  | coe c =>
    have hc' : e < c := by exact_mod_cast hc
    rw [ages_coe]
    have d : ∀ y ∈ Ioo e c, HasDerivAt (fun t : ℝ => -Real.exp (-(t / Real.exp θ.2) ^ Real.exp θ.1)) (weibullPdf θ y) y := fun y hy => weibull_deriv θ (pos y hy.1)
    have hi := intervalIntegral.integrableOn_deriv_of_nonneg (weibull_cont θ).continuousOn d fun y hy => (weibullPdf_pos θ (pos y hy.1)).le
    have hv := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le hc'.le (weibull_cont θ).continuousOn d ((intervalIntegrable_iff_integrableOn_Ioc_of_le hc'.le).2 hi)
    rw [intervalIntegral.integral_of_le hc'.le, integral_Ioc_eq_integral_Ioo] at hv
    rw [← ofReal_integral_eq_lintegral_ofReal (hi.mono_set Ioo_subset_Ioc_self) ((ae_restrict_iff' measurableSet_Ioo).2 (Filter.Eventually.of_forall fun y hy => (weibullPdf_pos θ (pos y hy.1)).le)), hv]
    congr 1
    simp only [weibullSf]
    ring

/-! ### What can be seen of a unit -/

/-- How a unit is watched.

* `seen e c r`: from the age `e` until `c`, all the time; and it is in the data only if it fails before `r`.
* `looked m t`: at the ages `t 1, ..., t (m - 1)` and no others, and it is in the data only if it fails between `t 0` and `t m`. -/
inductive Watch
  | seen (e : ℝ) (c r : WithTop ℝ)
  | looked (m : ℕ) (t : ℕ → WithTop ℝ)

/-- The ages are in their order, and none is below 0. -/
def Watch.Ok : Watch → Prop
  | seen e c r => 0 ≤ e ∧ (e : WithTop ℝ) < c ∧ c ≤ r
  | looked m t => 0 < m ∧ 0 ≤ t 0 ∧ ∀ k < m, t k < t (k + 1)

/-- What the likelihood is a density against: length for the ages at which it can be seen to fail and a point's weight for "still running at `c`"; and a point's weight for each pair of looks. -/
noncomputable def Watch.base : Watch → Measure ℝ
  | seen e c r => open Classical in volume.restrict (ages e c) + if c < r then Measure.dirac (c.untopD 0) else 0
  | looked m _ => ∑ k ∈ range m, Measure.dirac (k : ℝ)

/-- The likelihood of the unit's row when it is seen as `y`: for `seen`, a failure at the age `y` if it is before `c`, and else a unit still running at `c`; for `looked`, a failure between the looks `y` and
`y + 1`. Each over the chance to be in the window. (Where nothing can be seen it is 1, and that is never asked for.) -/
noncomputable def weibullRow (θ : ℝ × ℝ) : Watch → ℝ → ℝ
  | .seen e c r, y => open Classical in if y ∈ ages e c then weibullPdf θ y / (weibullSf θ e - weibullSf θ r) else if c < r then (weibullSf θ c - weibullSf θ r) / (weibullSf θ e - weibullSf θ r) else 1
  | .looked m t, y => if ⌊y⌋₊ < m then (weibullSf θ (t ⌊y⌋₊) - weibullSf θ (t (⌊y⌋₊ + 1))) / (weibullSf θ (t 0) - weibullSf θ (t m)) else 1

theorem looks_lt {m : ℕ} {t : ℕ → WithTop ℝ} (h : ∀ k < m, t k < t (k + 1)) : ∀ k ≤ m, 0 < k → t 0 < t k := by
  intro k
  induction k with
  | zero => intro _ h0; exact absurd h0 (lt_irrefl 0)
  | succ k ih =>
    intro hk _
    rcases Nat.eq_zero_or_pos k with rfl | h0
    · exact h 0 hk
    · exact (ih (by omega) h0).trans (h k hk)

theorem weibullRow_pos (θ : ℝ × ℝ) {W : Watch} (ok : W.Ok) (y : ℝ) : 0 < weibullRow θ W y := by
  cases W with
  | seen e c r =>
    obtain ⟨he, hc, hr⟩ := ok
    have he' : (0 : WithTop ℝ) ≤ (e : WithTop ℝ) := by exact_mod_cast he
    have w : 0 < weibullSf θ e - weibullSf θ r := sub_pos.2 (weibullSf_strict θ he' (hc.trans_le hr))
    unfold weibullRow
    simp only
    split_ifs with h1 h2
    · exact div_pos (weibullPdf_pos θ (he.trans_lt h1.1)) w
    · exact div_pos (sub_pos.2 (weibullSf_strict θ (he'.trans hc.le) h2)) w
    · exact one_pos
  | looked m t =>
    obtain ⟨hm, h0, h⟩ := ok
    unfold weibullRow
    simp only
    split_ifs with h1
    · refine div_pos (sub_pos.2 (weibullSf_strict θ ?_ (h _ h1))) (sub_pos.2 (weibullSf_strict θ h0 (looks_lt h m le_rfl hm)))
      rcases Nat.eq_zero_or_pos ⌊y⌋₊ with h2 | h2
      · rw [h2]; exact h0
      · exact h0.trans (looks_lt h _ h1.le h2).le
    · exact one_pos

theorem weibullSf_measurable (t : WithTop ℝ) : Measurable fun θ : ℝ × ℝ => weibullSf θ t := by
  induction t with
  | top => exact measurable_const
  | coe t => exact (((measurable_const.div (Real.measurable_exp.comp measurable_snd)).pow (Real.measurable_exp.comp measurable_fst)).neg).exp

theorem weibullRow_measurable (W : Watch) : Measurable fun z : (ℝ × ℝ) × ℝ => weibullRow z.1 W z.2 := by
  have sf : ∀ t, Measurable fun z : (ℝ × ℝ) × ℝ => weibullSf z.1 t := fun t => (weibullSf_measurable t).comp measurable_fst
  cases W with
  | seen e c r =>
    unfold weibullRow
    simp only
    have a : Measurable fun z : (ℝ × ℝ) × ℝ => Real.exp z.1.2 := Real.measurable_exp.comp (measurable_snd.comp measurable_fst)
    have b : Measurable fun z : (ℝ × ℝ) × ℝ => Real.exp z.1.1 := Real.measurable_exp.comp (measurable_fst.comp measurable_fst)
    have q : Measurable fun z : (ℝ × ℝ) × ℝ => z.2 / Real.exp z.1.2 := measurable_snd.div a
    have f : Measurable fun z : (ℝ × ℝ) × ℝ => weibullPdf z.1 z.2 := ((b.div a).mul (q.pow (b.sub_const 1))).mul (q.pow b).neg.exp
    have d : Measurable fun z : (ℝ × ℝ) × ℝ => weibullSf z.1 e - weibullSf z.1 r := (sf _).sub (sf _)
    have g : Measurable fun z : (ℝ × ℝ) × ℝ => weibullSf z.1 c - weibullSf z.1 r := (sf _).sub (sf _)
    by_cases h : c < r
    · simp only [h, ite_true]
      exact Measurable.ite (measurable_snd (ages_measurable e c)) (f.div d) (g.div d)
    · simp only [h, ite_false]
      exact Measurable.ite (measurable_snd (ages_measurable e c)) (f.div d) measurable_const
  | looked m t =>
    have h : Measurable fun z : (ℝ × ℝ) × ℕ => if z.2 < m then (weibullSf z.1 (t z.2) - weibullSf z.1 (t (z.2 + 1))) / (weibullSf z.1 (t 0) - weibullSf z.1 (t m)) else 1 := by
      refine measurable_from_prod_countable_left fun k => ?_
      by_cases hk : k < m
      · simp only [hk, ite_true]
        exact ((weibullSf_measurable _).sub (weibullSf_measurable _)).div ((weibullSf_measurable _).sub (weibullSf_measurable _))
      · simp only [hk, ite_false]
        exact measurable_const
    exact h.comp (measurable_fst.prodMk (Nat.measurable_floor.comp measurable_snd))

/-- **All that can be seen of a unit has a likelihood of 1 in total**, whatever the parameters. -/
theorem weibullRow_total (θ : ℝ × ℝ) {W : Watch} (ok : W.Ok) : ∫⁻ y, ENNReal.ofReal (weibullRow θ W y) ∂W.base = 1 := by
  cases W with
  | seen e c r =>
    obtain ⟨he, hc, hr⟩ := ok
    have he' : (0 : WithTop ℝ) ≤ (e : WithTop ℝ) := by exact_mod_cast he
    have w : 0 < weibullSf θ e - weibullSf θ r := sub_pos.2 (weibullSf_strict θ he' (hc.trans_le hr))
    have first : ∫⁻ y in ages e c, ENNReal.ofReal (weibullRow θ (.seen e c r) y) = ENNReal.ofReal ((weibullSf θ e - weibullSf θ c) / (weibullSf θ e - weibullSf θ r)) := by
      have h : ∀ y ∈ ages e c, ENNReal.ofReal (weibullRow θ (.seen e c r) y) = ENNReal.ofReal (weibullPdf θ y) * ENNReal.ofReal (1 / (weibullSf θ e - weibullSf θ r)) := by
        intro y hy
        simp only [weibullRow, hy, ite_true]
        rw [← ENNReal.ofReal_mul (weibullPdf_pos θ (he.trans_lt hy.1)).le, mul_one_div]
      rw [setLIntegral_congr_fun (ages_measurable e c) h, lintegral_mul_const' _ _ ENNReal.ofReal_ne_top, weibull_between θ he hc,
        ← ENNReal.ofReal_mul (sub_pos.2 (weibullSf_strict θ he' hc)).le, mul_one_div]
    simp only [Watch.base]
    rw [lintegral_add_measure, first]
    split_ifs with h
    · have hct : c ≠ ⊤ := fun e => absurd h (by rw [e]; exact not_top_lt)
      obtain ⟨c', rfl⟩ := WithTop.ne_top_iff_exists.1 hct
      have out : c' ∉ ages e (c' : WithTop ℝ) := fun hy => lt_irrefl _ hy.2
      rw [lintegral_dirac]
      simp only [weibullRow, WithTop.untopD_coe, out, ite_false, h, ite_true]
      rw [← ENNReal.ofReal_add (div_nonneg (sub_pos.2 (weibullSf_strict θ he' hc)).le w.le) (div_nonneg (sub_pos.2 (weibullSf_strict θ (he'.trans hc.le) h)).le w.le), ← add_div,
        show weibullSf θ e - weibullSf θ c' + (weibullSf θ c' - weibullSf θ r) = weibullSf θ e - weibullSf θ r by ring, div_self w.ne', ENNReal.ofReal_one]
    · have : c = r := le_antisymm hr (not_lt.1 h)
      subst this
      simp [div_self w.ne']
  | looked m t =>
    obtain ⟨hm, h0, h⟩ := ok
    have w : 0 < weibullSf θ (t 0) - weibullSf θ (t m) := sub_pos.2 (weibullSf_strict θ h0 (looks_lt h m le_rfl hm))
    simp only [Watch.base]
    rw [lintegral_finsetSum_measure]
    simp only [lintegral_dirac]
    rw [← ENNReal.ofReal_sum_of_nonneg (f := fun k : ℕ => weibullRow θ (.looked m t) (k : ℝ)) fun k _ => (weibullRow_pos θ (W := .looked m t) ⟨hm, h0, h⟩ k).le]
    have e : ∀ k ∈ range m, weibullRow θ (.looked m t) (k : ℝ) = (weibullSf θ (t k) - weibullSf θ (t (k + 1))) / (weibullSf θ (t 0) - weibullSf θ (t m)) := by
      intro k hk
      simp only [weibullRow, Nat.floor_natCast, Finset.mem_range.1 hk, ite_true]
    rw [Finset.sum_congr rfl e, ← Finset.sum_div, Finset.sum_range_sub' (fun k => weibullSf θ (t k)), div_self w.ne', ENNReal.ofReal_one]

/-- **The guaranteed region of a Weibull.** The units are independent, and each is watched in a way of its own that is set beforehand. They are dealt into `B` parts, `R` times, and each part's guess is any
Weibulls with any weights that hang on its own units alone. Then the chance that the true Weibull is outside the region `2 (top - l(θ)) < cutOff` is `α` at most, with any number of units. -/
theorem guaranteed_weibull {ι J : Type*} [Fintype ι] [DecidableEq ι] [Fintype J] (W : ι → Watch) (ok : ∀ i, (W i).Ok) (θ₀ : ℝ × ℝ) {R B : ℕ} (hR : 0 < R) (hB : 2 ≤ B) (part : Fin R → ι → Fin B)
    (w : Fin R → Fin B → J → ℝ) (hw : ∀ r k j, 0 ≤ w r k j) (hw1 : ∀ r k, ∑ j, w r k j = 1)
    (G : Fin R → Fin B → J → (ι → ℝ) → ℝ × ℝ) (hG : ∀ r k j, Measurable (G r k j)) (own : ∀ r k j x y, (∀ i, part r i = k → x i = y i) → G r k j x = G r k j y)
    {α : ℝ} (hα : 0 < α) (top : (ι → ℝ) → ℝ) :
    Measure.pi (unitLaw (fun i => (W i).base) (fun θ i => weibullRow θ (W i)) θ₀)
      {x | cutOff B α (top x) (evidence fun r k => judged (fun θ i => weibullRow θ (W i)) (G r k) (w r k) (judges (part r) k) x) ≤ 2 * (top x - ∑ i, Real.log (weibullRow θ₀ (W i) (x i)))} ≤ ENNReal.ofReal α :=
  guaranteed_region (E := fun _ => ℝ) (p := fun θ i => weibullRow θ (W i)) (fun i => weibullRow_measurable (W i)) (fun θ i y => weibullRow_pos θ (ok i) y) (fun θ i => weibullRow_total θ (ok i)) θ₀ hR hB part w hw hw1 G hG own hα top

end Surpyval

#print axioms Surpyval.guaranteed_weibull
