import SurpyvalProofs.GuaranteedRegion
import Mathlib.MeasureTheory.Integral.IntegralEqImproper
import Mathlib.MeasureTheory.Function.Floor
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.MeasureTheory.Function.SpecialFunctions.Basic

/-!
# Every kind of row of a Weibull is a unit of the guaranteed region

Theorem 2 of `docs/proofs/guaranteed_bounds.rst`. The parameters are any two numbers, the logs of the shape and of the scale. `weibullSf θ t` is the chance to outlive `t`, which may be `⊤`.

* `Watch`: the time in which a unit can come into the data is cut into stretches, and in each the age of a failure is seen, or only that it failed there. So a unit that is watched until `c` and is still
  running there, one that is looked at now and then, one that came under observation late, and one that is only in the data because it failed before some age are all of this kind, and any mixture of these.
* `weibullRow_total`: the likelihoods of all that can be seen of such a unit add to 1, whatever the parameters.
* `guaranteed_weibull`: so the region holds for any such units; `guaranteed_weibull_any_order` with the deals as the package makes them.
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

/-- How a unit is watched. Its ages `t 0 < t 1 < ... < t m` cut the time in which it can come into the data into stretches: from `t 0`, the age at which it came under observation, to `t m`, after which it would
not be in the data (`⊤` if there is no such end). Where `s k` the age of a failure between `t k` and `t (k + 1)` is seen; elsewhere only that it failed there. A unit that is watched until `c` and then no more
has a last stretch from `c` on: that it fails there is that it is still running at `c`. -/
structure Watch where
  m : ℕ
  t : ℕ → WithTop ℝ
  s : ℕ → Prop

/-- The ages are in their order, and none is below 0. -/
def Watch.Ok (W : Watch) : Prop := 0 < W.m ∧ 0 ≤ W.t 0 ∧ ∀ k < W.m, W.t k < W.t (k + 1)

open Classical in
/-- What the likelihood is a density against: length where the age of a failure is seen, and a point's weight for each other stretch, the point `-(k + 1)` for stretch `k`. -/
noncomputable def Watch.base (W : Watch) : Measure ℝ :=
  ∑ k ∈ range W.m, if W.s k then volume.restrict (ages ((W.t k).untopD 0) (W.t (k + 1))) else Measure.dirac (-((k : ℝ) + 1))

/-- The stretch that a `y` below 0 stands for. -/
noncomputable def stretch (y : ℝ) : ℕ := ⌊-y⌋₊ - 1

/-- The likelihood of the unit's row when it is seen as `y`: for a `y` above 0 a failure at the age `y`, and else one in the stretch `stretch y`. Each over the chance to come into the data. (For a `y` that
stands for nothing it is 1, and that is never asked for.) -/
noncomputable def weibullRow (θ : ℝ × ℝ) (W : Watch) (y : ℝ) : ℝ :=
  if 0 < y then weibullPdf θ y / (weibullSf θ (W.t 0) - weibullSf θ (W.t W.m))
  else if stretch y < W.m then (weibullSf θ (W.t (stretch y)) - weibullSf θ (W.t (stretch y + 1))) / (weibullSf θ (W.t 0) - weibullSf θ (W.t W.m)) else 1

theorem Watch.Ok.from_start {W : Watch} (ok : W.Ok) : ∀ k ≤ W.m, W.t 0 ≤ W.t k := by
  intro k
  induction k with
  | zero => intro _; exact le_rfl
  | succ k ih => intro hk; exact (ih (by omega)).trans (ok.2.2 k hk).le

theorem Watch.Ok.nonneg {W : Watch} (ok : W.Ok) {k : ℕ} (hk : k ≤ W.m) : 0 ≤ W.t k := ok.2.1.trans (ok.from_start k hk)

/-- Its chance to come into the data is above 0. -/
theorem Watch.Ok.chance (θ : ℝ × ℝ) {W : Watch} (ok : W.Ok) : 0 < weibullSf θ (W.t 0) - weibullSf θ (W.t W.m) := by
  obtain ⟨k, hk⟩ : ∃ k, W.m = k + 1 := ⟨W.m - 1, by have := ok.1; omega⟩
  refine sub_pos.2 (weibullSf_strict θ ok.2.1 ?_)
  rw [hk]
  exact (ok.from_start k (by omega)).trans_lt (ok.2.2 k (by omega))

theorem weibullRow_pos (θ : ℝ × ℝ) {W : Watch} (ok : W.Ok) (y : ℝ) : 0 < weibullRow θ W y := by
  unfold weibullRow
  split_ifs with h1 h2
  · exact div_pos (weibullPdf_pos θ h1) (ok.chance θ)
  · exact div_pos (sub_pos.2 (weibullSf_strict θ (ok.nonneg h2.le) (ok.2.2 _ h2))) (ok.chance θ)
  · exact one_pos

theorem weibullSf_measurable (t : WithTop ℝ) : Measurable fun θ : ℝ × ℝ => weibullSf θ t := by
  induction t with
  | top => exact measurable_const
  | coe t => exact (((measurable_const.div (Real.measurable_exp.comp measurable_snd)).pow (Real.measurable_exp.comp measurable_fst)).neg).exp

theorem weibullRow_measurable (W : Watch) : Measurable fun z : (ℝ × ℝ) × ℝ => weibullRow z.1 W z.2 := by
  have sf : ∀ t, Measurable fun z : (ℝ × ℝ) × ℝ => weibullSf z.1 t := fun t => (weibullSf_measurable t).comp measurable_fst
  have a : Measurable fun z : (ℝ × ℝ) × ℝ => Real.exp z.1.2 := Real.measurable_exp.comp (measurable_snd.comp measurable_fst)
  have b : Measurable fun z : (ℝ × ℝ) × ℝ => Real.exp z.1.1 := Real.measurable_exp.comp (measurable_fst.comp measurable_fst)
  have q : Measurable fun z : (ℝ × ℝ) × ℝ => z.2 / Real.exp z.1.2 := measurable_snd.div a
  have f : Measurable fun z : (ℝ × ℝ) × ℝ => weibullPdf z.1 z.2 := ((b.div a).mul (q.pow (b.sub_const 1))).mul (q.pow b).neg.exp
  have d : Measurable fun z : (ℝ × ℝ) × ℝ => weibullSf z.1 (W.t 0) - weibullSf z.1 (W.t W.m) := (sf _).sub (sf _)
  have h : Measurable fun z : (ℝ × ℝ) × ℕ => if z.2 < W.m then (weibullSf z.1 (W.t z.2) - weibullSf z.1 (W.t (z.2 + 1))) / (weibullSf z.1 (W.t 0) - weibullSf z.1 (W.t W.m)) else 1 := by
    refine measurable_from_prod_countable_left fun k => ?_
    by_cases hk : k < W.m
    · simp only [hk, ite_true]
      exact ((weibullSf_measurable _).sub (weibullSf_measurable _)).div ((weibullSf_measurable _).sub (weibullSf_measurable _))
    · simp only [hk, ite_false]
      exact measurable_const
  have st : Measurable stretch := (measurable_from_nat (f := fun n : ℕ => n - 1)).comp (Nat.measurable_floor.comp measurable_neg)
  exact Measurable.ite (measurableSet_lt measurable_const measurable_snd) (f.div d) (h.comp (measurable_fst.prodMk (st.comp measurable_snd)))

/-- **All that can be seen of a unit has a likelihood of 1 in total**, whatever the parameters. -/
theorem weibullRow_total (θ : ℝ × ℝ) {W : Watch} (ok : W.Ok) : ∫⁻ y, ENNReal.ofReal (weibullRow θ W y) ∂W.base = 1 := by
  have w := ok.chance θ
  have each : ∀ k ∈ range W.m, ∫⁻ y, ENNReal.ofReal (weibullRow θ W y) ∂(open Classical in if W.s k then volume.restrict (ages ((W.t k).untopD 0) (W.t (k + 1))) else Measure.dirac (-((k : ℝ) + 1)))
      = ENNReal.ofReal ((weibullSf θ (W.t k) - weibullSf θ (W.t (k + 1))) / (weibullSf θ (W.t 0) - weibullSf θ (W.t W.m))) := by
    intro k hk
    have hk := Finset.mem_range.1 hk
    have lt := ok.2.2 k hk
    have h0 := ok.nonneg hk.le
    split_ifs with h
    · obtain ⟨e, he⟩ := WithTop.ne_top_iff_exists.1 (ne_top_of_lt lt)
      rw [← he] at h0 lt ⊢
      have h0 : 0 ≤ e := by exact_mod_cast h0
      have c : ∀ y ∈ ages e (W.t (k + 1)), ENNReal.ofReal (weibullRow θ W y) = ENNReal.ofReal (weibullPdf θ y) * ENNReal.ofReal (1 / (weibullSf θ (W.t 0) - weibullSf θ (W.t W.m))) := by
        intro y hy
        have y0 : 0 < y := h0.trans_lt hy.1
        simp only [weibullRow, y0, ite_true]
        rw [← ENNReal.ofReal_mul (weibullPdf_pos θ y0).le, mul_one_div]
      rw [WithTop.untopD_coe, setLIntegral_congr_fun (ages_measurable e _) c, lintegral_mul_const' _ _ ENNReal.ofReal_ne_top, weibull_between θ h0 lt,
        ← ENNReal.ofReal_mul (sub_pos.2 (weibullSf_strict θ (by exact_mod_cast h0) lt)).le, mul_one_div]
    · have n : ¬ (0 : ℝ) < -((k : ℝ) + 1) := by have : (0 : ℝ) ≤ k := Nat.cast_nonneg k
                                                linarith
      have st : stretch (-((k : ℝ) + 1)) = k := by
        unfold stretch
        rw [neg_neg, show (k : ℝ) + 1 = ((k + 1 : ℕ) : ℝ) by push_cast; ring, Nat.floor_natCast]
        rfl
      rw [lintegral_dirac]
      simp only [weibullRow, n, ite_false, st, hk, ite_true]
  unfold Watch.base
  rw [lintegral_finsetSum_measure, Finset.sum_congr rfl each, ← ENNReal.ofReal_sum_of_nonneg fun k hk => (div_pos (sub_pos.2 (weibullSf_strict θ (ok.nonneg (Finset.mem_range.1 hk).le) (ok.2.2 k (Finset.mem_range.1 hk)))) w).le,
    ← Finset.sum_div, Finset.sum_range_sub' (fun k => weibullSf θ (W.t k)), div_self w.ne', ENNReal.ofReal_one]

/-- **The guaranteed region of a Weibull.** The units are independent, and each is watched in a way of its own that is set beforehand. They are dealt into `B` parts, `R` times, and each part's guess is any
Weibulls, with fixed weights, that hang on its own units alone. Then the chance that the true Weibull is outside the region `2 (top - l(θ)) < cutOff` is `α` at most, with any number of units. -/
theorem guaranteed_weibull {ι J : Type*} [Fintype ι] [DecidableEq ι] [Fintype J] (W : ι → Watch) (ok : ∀ i, (W i).Ok) (θ₀ : ℝ × ℝ) {R B : ℕ} (hR : 0 < R) (hB : 2 ≤ B) (part : Fin R → ι → Fin B)
    (w : Fin R → Fin B → J → ℝ) (hw : ∀ r k j, 0 ≤ w r k j) (hw1 : ∀ r k, ∑ j, w r k j = 1)
    (G : Fin R → Fin B → J → (ι → ℝ) → ℝ × ℝ) (hG : ∀ r k j, Measurable (G r k j)) (own : ∀ r k j x y, (∀ i, part r i = k → x i = y i) → G r k j x = G r k j y)
    {α : ℝ} (hα : 0 < α) (top : (ι → ℝ) → ℝ) :
    Measure.pi (unitLaw (fun i => (W i).base) (fun θ i => weibullRow θ (W i)) θ₀)
      {x | cutOff B α (top x) (evidence fun r k => judged (fun θ i => weibullRow θ (W i)) (G r k) (w r k) (judges (part r) k) x) ≤ 2 * (top x - ∑ i, Real.log (weibullRow θ₀ (W i) (x i)))} ≤ ENNReal.ofReal α :=
  guaranteed_region (E := fun _ => ℝ) (p := fun θ i => weibullRow θ (W i)) (fun i => weibullRow_measurable (W i)) (fun θ i y => weibullRow_pos θ (ok i) y) (fun θ i => weibullRow_total θ (ok i)) θ₀ hR hB part w hw hw1 G hG own hα top

/-- The same where the units' places in an order that hangs on the data are dealt, by age say, over the data and the draw `D` of the deals (`guaranteed_any_order`). -/
theorem guaranteed_weibull_any_order {ι J : Type*} [Fintype ι] [DecidableEq ι] [Fintype J] (W : ι → Watch) (ok : ∀ i, (W i).Ok) (θ₀ : ℝ × ℝ) {R B : ℕ} (hR : 0 < R) (hB : 2 ≤ B)
    (w : Fin R → Fin B → J → ℝ) (hw : ∀ r k j, 0 ≤ w r k j) (hw1 : ∀ r k, ∑ j, w r k j = 1)
    (G : (Fin R → ι → Fin B) → Fin R → Fin B → J → (ι → ℝ) → ℝ × ℝ) (hG : ∀ d r k j, Measurable (G d r k j)) (own : ∀ d r k j x y, (∀ i, d r i = k → x i = y i) → G d r k j x = G d r k j y)
    (D : (Fin R → ι → Fin B) → ℝ≥0∞) (hD : ∑ d, D d = 1) (even : ∀ (π : Equiv.Perm ι) d, D (fun r i => d r (π i)) = D d)
    (order : (ι → ℝ) → Equiv.Perm ι) (ho : ∀ π, MeasurableSet {x | order x = π}) {α : ℝ} (hα : 0 < α) (top : (ι → ℝ) → ℝ) :
    ∑ d, D d * Measure.pi (unitLaw (fun i => (W i).base) (fun θ i => weibullRow θ (W i)) θ₀)
      {x | cutOff B α (top x) (evidence fun r k => judged (fun θ i => weibullRow θ (W i)) (G (fun r i => d r (order x i)) r k) (w r k) (judges (fun i => d r (order x i)) k) x)
        ≤ 2 * (top x - ∑ i, Real.log (weibullRow θ₀ (W i) (x i)))} ≤ ENNReal.ofReal α :=
  guaranteed_any_order (E := fun _ => ℝ) (p := fun θ i => weibullRow θ (W i)) (fun i => weibullRow_measurable (W i)) (fun θ i y => weibullRow_pos θ (ok i) y) (fun θ i => weibullRow_total θ (ok i)) θ₀ hR hB w hw hw1 G hG own D hD even
    order ho hα top

end Surpyval

#print axioms Surpyval.guaranteed_weibull
#print axioms Surpyval.guaranteed_weibull_any_order
