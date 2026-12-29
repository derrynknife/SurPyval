import SurpyvalProofs.AdditiveWeibullCeiling

/-!
# A Weibull whose shape goes to 0, where every unit entered late

**Theorems 14 (b) and 15 (c)** of `docs/proofs/additive_weibull.rst`. A Weibull with the shape `s` and the hazard `v x ^ (s - 1)` costs a unit `v (x ^ s - e ^ s) / s` over its time
watched, which has the limit `v log (x / e)` at the shape 0, where the hazard is `v / x`. `next` is the log-likelihood in `s`, `v` and the coefficients with that limit at `s = 0`; there it is
`limitLik`, the `ℓ₀` of the page.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveWeibullNearZero

open Surpyval.AdditiveDefinitions Surpyval.AdditiveWeibullData Surpyval.AdditiveWeibullFar Surpyval.AdditiveWeibullShapes Surpyval.AdditiveWeibullHighest
  Surpyval.AdditiveWeibullCeiling

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {p : ℕ} {D : WatchData ι p}

/-- The hazard at `x` over `v`: `x ^ (s - 1)`. -/
noncomputable def hazN (D : WatchData ι p) (s : ℝ) (i : ι) : ℝ := D.x i ^ (s - 1)

/-- The loss over `v`: `(x ^ s - e ^ s) / s`, and `log (x / e)` at 0. -/
noncomputable def losN (D : WatchData ι p) (s : ℝ) (i : ι) : ℝ := grow s (log (D.x i)) - grow s (log (D.e i))

/-- The hazard of a unit, `v x ^ (s - 1) + β ⬝ᵥ z`. -/
noncomputable def hN (D : WatchData ι p) (s v : ℝ) (β : Fin p → ℝ) (i : ι) : ℝ := v * hazN D s i + β ⬝ᵥ D.z i

/-- What its time watched costs. -/
noncomputable def gN (D : WatchData ι p) (s v : ℝ) (β : Fin p → ℝ) (i : ι) : ℝ := v * losN D s i + D.time i * (β ⬝ᵥ D.z i)

/-- The log-likelihood in `s`, `v` and `β`. -/
noncomputable def next (D : WatchData ι p) (s v : ℝ) (β : Fin p → ℝ) : ℝ := lin D (hazN D s) (losN D s) v β

/-- The points at which it is a number: `v ≥ 0`, no hazard below 0, and those of the failures above 0. -/
def Ok (D : WatchData ι p) (s v : ℝ) (β : Fin p → ℝ) : Prop := 0 ≤ v ∧ (∀ i, 0 ≤ hN D s v β i) ∧ ∀ i ∈ D.failed, 0 < hN D s v β i

lemma next_eq (s v : ℝ) (β : Fin p → ℝ) : next D s v β = ∑ i ∈ D.failed, D.n i * log (hN D s v β i) - ∑ i, D.n i * gN D s v β i := rfl

/-- At the shape 0 it is `ℓ₀`. -/
lemma next_zero (hD : D.Legal) (he : ∀ i, 0 < D.e i) (v : ℝ) (β : Fin p → ℝ) : next D 0 v β = limitLik D v β := by
  have h1 : hazN D 0 = fun i => 1 / D.x i := by funext i; rw [hazN, zero_sub, rpow_neg (hD.x_pos i).le, rpow_one, one_div]
  have h2 : losN D 0 = fun i => log (D.x i / D.e i) := by funext i; simp [losN, grow, log_div (hD.x_pos i).ne' (he i).ne']
  rw [next, h1, h2]; rfl

lemma grow_log {s x : ℝ} (hs : s ≠ 0) (hx : 0 < x) : grow s (log x) = (x ^ s - 1) / s := by
  rw [grow, if_neg hs, rpow_def_of_pos hx, mul_comm]

/-! ### The Weibulls in these words -/

/-- For a shape `s ≤ 1` the support is that no hazard is below 0, and the log-likelihood is `next` at `v = t s / xb ^ s`. -/
lemma weib_next (hD : D.Legal) (he : ∀ i, 0 < D.e i) {xb s t : ℝ} (hxb : 0 < xb) (hs : 0 < s) (hs1 : s ≤ 1) (ht : 0 < t) (β : Fin p → ℝ) :
    D.logLik (weib xb s t) β = next D s (t * s / xb ^ s) β ∧ (D.Finite (weib xb s t) β ↔ Ok D s (t * s / xb ^ s) β) := by
  have xs : 0 < xb ^ s := rpow_pos_of_pos hxb s
  set v := t * s / xb ^ s with hv
  have v0 : 0 < v := by positivity
  have hz : ∀ i, (weib xb s t).haz (D.x i) = v * hazN D s i := fun i => by
    have := hD.x_pos i
    rw [hazN, rpow_sub_one this.ne']; simp only [weib, hv]; rw [div_rpow this.le hxb.le]; field_simp
  have hc : ∀ y, 0 < y → (weib xb s t).cum y = v * y ^ s / s := fun y hy => by
    simp only [weib, hv]; rw [div_rpow hy.le hxb.le]; field_simp
  have hl : ∀ i, (weib xb s t).cum (D.x i) - (weib xb s t).cum (D.e i) = v * losN D s i := fun i => by
    rw [hc _ (hD.x_pos i), hc _ (he i), losN, grow_log hs.ne' (hD.x_pos i), grow_log hs.ne' (he i)]; field_simp; ring
  have hh : ∀ i, D.haz (weib xb s t) β i = hN D s v β i := fun i => by rw [WatchData.haz, hz]; rfl
  refine ⟨lin_eq hz hl β, ⟨fun h => ⟨v0.le, fun i => hh i ▸ (h.1 i).1, fun i hi => hh i ▸ h.2 i hi⟩, fun h => ⟨fun i => ?_, fun i hi => hh i ▸ h.2.2 i hi⟩⟩⟩
  -- `y (β ⬝ᵥ z) ≥ - v y x ^ (s - 1)`, and that is no more than `v y ^ s / s` for `y ≤ x`
  have cu : ∀ y, 0 < y → y ≤ D.x i → 0 ≤ D.cumAt (weib xb s t) β i y := fun y hy hyx => by
    have h1 := h.2.1 i
    rw [hN, hazN] at h1
    have h2 : D.x i ^ (s - 1) ≤ y ^ (s - 1) := rpow_le_rpow_of_nonpos hy hyx (by linarith)
    have h3 : y * y ^ (s - 1) = y ^ s := by rw [rpow_sub_one hy.ne']; field_simp
    have h4 : 0 < y ^ s := rpow_pos_of_pos hy s
    have h5 : v * y ^ s ≤ v * y ^ s / s := by rw [le_div_iff₀ hs]; nlinarith [mul_pos v0 h4]
    rw [WatchData.cumAt, hc y hy]
    nlinarith [mul_nonneg hy.le h1, mul_le_mul_of_nonneg_left h2 (mul_pos v0 hy).le]
  exact ⟨hh i ▸ h.2.1 i, cu _ (hD.x_pos i) le_rfl, cu _ (he i) (hD.e_lt i).le⟩

/-- Every `v > 0` is that of a member. -/
lemma member_of {xb s v : ℝ} (hxb : 0 < xb) (hs : 0 < s) : v * xb ^ s / s * s / xb ^ s = v := by
  have := (rpow_pos_of_pos hxb s).ne'; field_simp

/-! ### Bounds for all shapes from 0 to a half -/

lemma hazN_pos (hD : D.Legal) (s : ℝ) (i : ι) : 0 < hazN D s i := rpow_pos_of_pos (hD.x_pos i) _

lemma hazN_cont (hD : D.Legal) (i : ι) : Continuous fun s => hazN D s i :=
  (Real.continuous_const_rpow (hD.x_pos i).ne').comp (continuous_id.sub continuous_const)

lemma losN_cont (i : ι) : Continuous fun s => losN D s i := (grow_cont _).sub (grow_cont _)

/-- The hazard falls, so that the time watched costs more than at the last hazard. -/
lemma excess_pos (hD : D.Legal) (he : ∀ i, 0 < D.e i) {s : ℝ} (hs1 : s < 1) (i : ι) : 0 < losN D s i - D.time i * hazN D s i := by
  have ei := he i
  have d : ∀ y : ℝ, 0 < y → HasDerivAt (fun y => grow s (log y)) (y ^ (s - 1)) y := fun y hy => by
    by_cases h : s = 0
    · subst h
      simp only [grow, if_true, zero_sub]
      rw [rpow_neg hy.le, rpow_one]; exact hasDerivAt_log hy.ne'
    · have h1 : HasDerivAt (fun y : ℝ => (y ^ s - 1) / s) (s * y ^ (s - 1) / s) y := ((Real.hasDerivAt_rpow_const (Or.inl hy.ne')).sub_const 1).div_const s
      rw [mul_div_cancel_left₀ _ h] at h1
      refine h1.congr_of_eventuallyEq ?_
      filter_upwards [eventually_gt_nhds hy] with z hz using grow_log h hz
  obtain ⟨c, hc, h⟩ := exists_hasDerivAt_eq_slope (fun y => grow s (log y)) (fun y => y ^ (s - 1)) (hD.e_lt i)
    (fun y hy => (d y (ei.trans_le hy.1)).continuousAt.continuousWithinAt) fun y hy => d y (ei.trans hy.1)
  have t := hD.time_pos i
  have c0 : 0 < c := ei.trans hc.1
  have lt : D.x i ^ (s - 1) < c ^ (s - 1) := rpow_lt_rpow_of_neg c0 hc.2 (by linarith)
  have e : losN D s i = D.time i * c ^ (s - 1) := by
    have t' : D.x i - D.e i ≠ 0 := t.ne'
    rw [eq_div_iff t'] at h
    rw [losN, ← h, mul_comm, WatchData.time]
  rw [e, hazN]; nlinarith

/-- What the time watched costs, from the hazard. -/
lemma gN_eq (s v : ℝ) (β : Fin p → ℝ) (i : ι) : gN D s v β i = v * (losN D s i - D.time i * hazN D s i) + D.time i * hN D s v β i := by
  rw [gN, hN]; ring

/-- For coefficients there are others that the units see the same, and that are bounded by what they see. -/
lemma coef_reduce (D : WatchData ι p) : ∃ K, 0 ≤ K ∧ ∀ (β : Fin p → ℝ) (R : ℝ), (∀ i, |β ⬝ᵥ D.z i| ≤ R) → 0 ≤ R → ∃ β', (∀ i, β' ⬝ᵥ D.z i = β ⬝ᵥ D.z i) ∧ ‖β'‖ ≤ K * R := by
  let L : (Fin p → ℝ) →ₗ[ℝ] (ι → ℝ) :=
    { toFun := fun β i => β ⬝ᵥ D.z i
      map_add' := fun a b => by funext i; simp [add_dotProduct]
      map_smul' := fun c a => by funext i; simp [smul_dotProduct] }
  obtain ⟨g, hg⟩ := L.rangeRestrict.exists_rightInverse_of_surjective L.range_rangeRestrict
  let g' : L.range →L[ℝ] (Fin p → ℝ) := LinearMap.toContinuousLinearMap g
  refine ⟨‖g'‖, g'.opNorm_nonneg, fun β R h hR => ⟨g (L.rangeRestrict β), fun i => ?_, ?_⟩⟩
  · have := LinearMap.congr_fun hg (L.rangeRestrict β)
    have := congrArg (fun y : L.range => (y : ι → ℝ) i) this
    exact this
  · refine (g'.le_opNorm (L.rangeRestrict β)).trans (mul_le_mul_of_nonneg_left ?_ g'.opNorm_nonneg)
    exact (pi_norm_le_iff_of_nonneg hR).2 fun i => by rw [Real.norm_eq_abs]; exact h i

/-- The likelihood in these words. -/
noncomputable def likN (D : WatchData ι p) (y : ℝ × ℝ × (Fin p → ℝ)) : ℝ := (∏ i ∈ D.failed, hN D y.1 y.2.1 y.2.2 i ^ D.n i) * exp (-∑ i, D.n i * gN D y.1 y.2.1 y.2.2 i)

lemma likN_eq {s v : ℝ} {β : Fin p → ℝ} (h : ∀ i ∈ D.failed, 0 < hN D s v β i) : likN D (s, v, β) = exp (next D s v β) := by
  rw [likN, next_eq, sub_eq_add_neg, exp_add, exp_sum]
  congr 1
  exact Finset.prod_congr rfl fun i hi => by rw [rpow_def_of_pos (h i hi), mul_comm]

/-- The points of a level, for the shapes from 0 to a half, are, but for coefficients that the units see the same, in a closed and bounded set with `v > 0`. -/
lemma level_next (hD : D.Legal) (he : ∀ i, 0 < D.e i) {f : ι} (hf : f ∈ D.failed) {Bf : Finset ι} {w : ι → ℝ} (hb : Balance D Bf w) (hm : f ∈ Bf) (M : ℝ) :
    ∃ v₁ v₂ K, 0 < v₁ ∧ ∀ s ∈ Icc (0 : ℝ) (1 / 2), ∀ v β, Ok D s v β → M ≤ next D s v β → v₁ ≤ v ∧ v ≤ v₂ ∧ ∃ β', (∀ i, β' ⬝ᵥ D.z i = β ⬝ᵥ D.z i) ∧ ‖β'‖ ≤ K := by
  obtain ⟨U, U1, hU⟩ := common_bound (lo := 0) (hi := 1 / 2) fun i => (hazN_cont hD i).continuousOn
  have U0 : 0 < U := by linarith
  have nf := hD.n_pos f
  have wf := hb.pos f hm
  obtain ⟨c, c0, hc⟩ := positive_bound (lo := 0) (hi := 1 / 2) (f := fun s => losN D s f - D.time f * hazN D s f)
    ((losN_cont f).sub (continuous_const.mul (hazN_cont hD f))).continuousOn fun s hs => excess_pos hD he (by linarith [hs.2]) f
  set V := ∑ i ∈ Bf, w i / w f with hV
  have V0 : 0 < V := Finset.sum_pos (fun i hi => div_pos (hb.pos i hi) wf) ⟨f, hm⟩
  have gn : ∀ s ∈ Icc (0 : ℝ) (1 / 2), ∀ v β, Ok D s v β → ∀ i, D.time i * hN D s v β i ≤ gN D s v β i := fun s hs v β h i => by
    rw [gN_eq]; exact le_add_of_nonneg_left (mul_nonneg h.1 (excess_pos hD he (by linarith [hs.2]) i).le)
  -- (b): the log of a failure's hazard less half of what its time costs
  have each : ∀ s ∈ Icc (0 : ℝ) (1 / 2), ∀ v β, Ok D s v β → ∀ i ∈ D.failed, log (hN D s v β i) - gN D s v β i / 2 ≤ |log (D.time i / 2)| := fun s hs v β h i hi => by
    have h0 := h.2.2 i hi
    have t := hD.time_pos i
    have a := log_le_sub_one_of_pos (show 0 < D.time i / 2 * hN D s v β i by positivity)
    rw [log_mul (by positivity) h0.ne'] at a
    linarith [gn s hs v β h i, neg_abs_le (log (D.time i / 2))]
  -- (a): the balanced failure
  have bal : ∀ s ∈ Icc (0 : ℝ) (1 / 2), ∀ v β, Ok D s v β → hN D s v β f ≤ V * U * v := fun s hs v β h => by
    have e : ∑ i ∈ Bf, w i * hN D s v β i = ∑ i ∈ Bf, w i * (v * hazN D s i) := by
      simp only [hN, mul_add, Finset.sum_add_distrib, balance_cancel hb β, add_zero]
    have le : w f * hN D s v β f ≤ ∑ i ∈ Bf, w i * hN D s v β i :=
      Finset.single_le_sum (f := fun i => w i * hN D s v β i) (fun i hi => mul_nonneg (hb.pos i hi).le (h.2.1 i)) hm
    rw [e] at le
    have : ∑ i ∈ Bf, w i * (v * hazN D s i) ≤ ∑ i ∈ Bf, w i * (v * U) :=
      Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hU i s hs) h.1) (hb.pos i hi).le
    have e2 : ∑ i ∈ Bf, w i * (v * U) = w f * (V * U * v) := by
      rw [hV, ← Finset.sum_mul, ← Finset.sum_div]; field_simp
    exact le_of_mul_le_mul_left (le.trans (this.trans_eq e2)) wf
  have gpos : ∀ s ∈ Icc (0 : ℝ) (1 / 2), ∀ v β, Ok D s v β → ∀ i, 0 ≤ gN D s v β i := fun s hs v β h i =>
    (mul_nonneg (hD.time_pos i).le (h.2.1 i)).trans (gn s hs v β h i)
  set C := ∑ i ∈ D.failed, D.n i * |log (D.time i / 2)| with hC
  have C0 : 0 ≤ C := Finset.sum_nonneg fun i _ => mul_nonneg (hD.n_pos i).le (abs_nonneg _)
  -- half of the loss of any one unit is left
  have left : ∀ s ∈ Icc (0 : ℝ) (1 / 2), ∀ v β, Ok D s v β → ∀ j, next D s v β ≤ C - D.n j / 2 * gN D s v β j := fun s hs v β h j => by
    have a : ∑ i ∈ D.failed, D.n i * log (hN D s v β i) ≤ C + ∑ i ∈ D.failed, D.n i / 2 * gN D s v β i := by
      rw [hC, ← Finset.sum_add_distrib]
      exact Finset.sum_le_sum fun i hi => by nlinarith [each s hs v β h i hi, hD.n_pos i]
    have b : ∑ i ∈ D.failed, D.n i / 2 * gN D s v β i ≤ ∑ i, D.n i / 2 * gN D s v β i :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun i _ _ => mul_nonneg (half_pos_real (hD.n_pos i)).le (gpos s hs v β h i)
    have c : D.n j / 2 * gN D s v β j ≤ ∑ i, D.n i / 2 * gN D s v β i :=
      Finset.single_le_sum (f := fun i => D.n i / 2 * gN D s v β i) (fun i _ => mul_nonneg (half_pos_real (hD.n_pos i)).le (gpos s hs v β h i)) (Finset.mem_univ j)
    have d : ∑ i, D.n i * gN D s v β i = ∑ i, D.n i / 2 * gN D s v β i + ∑ i, D.n i / 2 * gN D s v β i := by
      rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [next_eq, d]; linarith
  obtain ⟨v₁, v₂, v10, hv12⟩ := scale_bounds (C₀ := C + D.n f * log (V * U)) (N₁ := D.n f) (N₂ := 0) (U := 1) (c := D.n f * c) (M := M) nf le_rfl one_pos (by positivity)
  have scale : ∀ s ∈ Icc (0 : ℝ) (1 / 2), ∀ v β, Ok D s v β → M ≤ next D s v β → v₁ ≤ v ∧ v ≤ v₂ := fun s hs v β h hM => by
    have hf0 := h.2.2 f hf
    have v0 : 0 < v := by
      rcases h.1.eq_or_lt with h0 | h0
      · have := bal s hs v β h; rw [← h0, mul_zero] at this; rw [← h0] at hf0; linarith
      · exact h0
    refine hv12 v v0 (hM.trans ?_)
    have a : D.n f * log (hN D s v β f) ≤ D.n f * log (V * U) + D.n f * log v := by
      rw [← mul_add, ← log_mul (by positivity) v0.ne']
      exact mul_le_mul_of_nonneg_left (log_le_log hf0 (bal s hs v β h)) nf.le
    have b : D.n f * c * v ≤ D.n f * gN D s v β f := by
      rw [mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ nf.le
      rw [gN_eq, mul_comm c]
      exact le_add_of_le_of_nonneg (mul_le_mul_of_nonneg_left (hc s hs) h.1) (mul_nonneg (hD.time_pos f).le (h.2.1 f))
    have d : ∑ i ∈ D.failed.erase f, D.n i * log (hN D s v β i) ≤ C + ∑ i ∈ D.failed.erase f, D.n i * gN D s v β i := by
      have : ∑ i ∈ D.failed.erase f, D.n i * |log (D.time i / 2)| ≤ C :=
        Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _) fun i _ _ => mul_nonneg (hD.n_pos i).le (abs_nonneg _)
      refine le_trans ?_ (add_le_add_left this _)
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun i hi => ?_
      have ni := hD.n_pos i
      have g0 := gpos s hs v β h i
      nlinarith [each s hs v β h i (Finset.mem_of_mem_erase hi)]
    have g : D.n f * gN D s v β f + ∑ i ∈ D.failed.erase f, D.n i * gN D s v β i ≤ ∑ i, D.n i * gN D s v β i := by
      rw [Finset.add_sum_erase _ (fun i => D.n i * gN D s v β i) hf]
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun i _ _ => mul_nonneg (hD.n_pos i).le (gpos s hs v β h i)
    rw [next_eq, ← Finset.add_sum_erase _ _ hf]
    rw [zero_mul, add_zero]
    linarith
  obtain ⟨K, K0, hK⟩ := coef_reduce D
  have n2 : ∀ i, 0 < D.n i / 2 * D.time i := fun i => mul_pos (half_pos_real (hD.n_pos i)) (hD.time_pos i)
  have W0 : 0 ≤ C + |M| := by positivity
  refine ⟨v₁, v₂, K * (|U * v₂| + ∑ i, (C + |M|) / (D.n i / 2 * D.time i)), v10, fun s hs v β h hM => ?_⟩
  obtain ⟨h1, h2⟩ := scale s hs v β h hM
  refine ⟨h1, h2, hK β _ (fun i => ?_) (add_nonneg (abs_nonneg _) (Finset.sum_nonneg fun i _ => div_nonneg W0 (n2 i).le))⟩
  have low : -(U * v₂) ≤ β ⬝ᵥ D.z i := by
    have a := h.2.1 i
    rw [hN] at a
    have b := mul_le_mul_of_nonneg_left (hU i s hs) h.1
    nlinarith [mul_le_mul_of_nonneg_left h2 U0.le]
  have up : D.n i / 2 * D.time i * hN D s v β i ≤ C + |M| := by
    have a := left s hs v β h i
    have b := mul_le_mul_of_nonneg_left (gn s hs v β h i) (half_pos_real (hD.n_pos i)).le
    linarith [neg_abs_le M]
  have up' : β ⬝ᵥ D.z i ≤ (C + |M|) / (D.n i / 2 * D.time i) := by
    refine le_trans ?_ ((le_div_iff₀ (n2 i)).2 (by linarith : hN D s v β i * (D.n i / 2 * D.time i) ≤ C + |M|))
    rw [hN]; exact le_add_of_nonneg_left (mul_nonneg h.1 (hazN_pos hD s i).le)
  have s0 : (C + |M|) / (D.n i / 2 * D.time i) ≤ ∑ i, (C + |M|) / (D.n i / 2 * D.time i) :=
    Finset.single_le_sum (f := fun i => (C + |M|) / (D.n i / 2 * D.time i)) (fun j _ => div_nonneg W0 (n2 j).le) (Finset.mem_univ i)
  have := le_abs_self (U * v₂)
  have := div_nonneg W0 (n2 i).le
  have := abs_nonneg (U * v₂)
  exact abs_le.2 ⟨by linarith, by linarith⟩

/-! ### Theorem 14 (b) -/

lemma hN_cont (hD : D.Legal) (i : ι) : Continuous fun y : ℝ × ℝ × (Fin p → ℝ) => hN D y.1 y.2.1 y.2.2 i :=
  ((continuous_fst.comp continuous_snd).mul ((hazN_cont hD i).comp continuous_fst)).add ((continuous_snd.comp continuous_snd).dotProduct continuous_const)

lemma gN_cont (i : ι) : Continuous fun y : ℝ × ℝ × (Fin p → ℝ) => gN D y.1 y.2.1 y.2.2 i :=
  ((continuous_fst.comp continuous_snd).mul ((losN_cont i).comp continuous_fst)).add (continuous_const.mul ((continuous_snd.comp continuous_snd).dotProduct continuous_const))

lemma hN_cont_s (hD : D.Legal) (v : ℝ) (β : Fin p → ℝ) (i : ι) : Continuous fun s => hN D s v β i := (continuous_const.mul (hazN_cont hD i)).add continuous_const

lemma gN_cont_s (v : ℝ) (β : Fin p → ℝ) (i : ι) : Continuous fun s => gN D s v β i := (continuous_const.mul (losN_cont i)).add continuous_const

lemma next_cont_at (hD : D.Legal) {v : ℝ} {β : Fin p → ℝ} (h : ∀ i, 0 < hN D 0 v β i) : ContinuousAt (fun s => next D s v β) 0 := by
  have c1 : ∀ i ∈ D.failed, ContinuousAt (fun s => D.n i * log (hN D s v β i)) 0 := fun i _ =>
    continuousAt_const.mul ((hN_cont_s hD v β i).continuousAt.log (h i).ne')
  have c2 : Continuous fun s => ∑ i, D.n i * gN D s v β i := continuous_finsetSum _ fun i _ => continuous_const.mul (gN_cont_s v β i)
  exact (tendsto_finsetSum _ fun i hi => (c1 i hi).tendsto).sub c2.continuousAt

lemma likN_cont (hD : D.Legal) : Continuous (likN D) :=
  (continuous_finsetProd _ fun i _ => (hN_cont hD i).rpow_const fun _ => Or.inr (hD.n_pos i).le).mul
    (Real.continuous_exp.comp (continuous_finsetSum _ fun i _ => continuous_const.mul (gN_cont i)).neg)

lemma next_congr {s v : ℝ} {β β' : Fin p → ℝ} (h : ∀ i, β' ⬝ᵥ D.z i = β ⬝ᵥ D.z i) : next D s v β' = next D s v β ∧ (Ok D s v β' ↔ Ok D s v β) := by
  have h1 : ∀ i, hN D s v β' i = hN D s v β i := fun i => by rw [hN, hN, h]
  have h2 : ∀ i, gN D s v β' i = gN D s v β i := fun i => by rw [gN, gN, h]
  exact ⟨by simp only [next_eq, h1, h2], by simp only [Ok, h1]⟩

/-- The point `(1, 0)` has a log-likelihood at every shape. -/
lemma ok_one (hD : D.Legal) (s : ℝ) : Ok D s 1 0 := by
  have : ∀ i, 0 < hN D s 1 0 i := fun i => by rw [hN, one_mul, zero_dotProduct, add_zero]; exact hazN_pos hD s i
  exact ⟨zero_le_one, fun i => (this i).le, fun i _ => this i⟩

/-- `v, β` is a highest point of `ℓ₀`: over `v ≥ 0` and the coefficients with no hazard `v / x + β ⬝ᵥ z` below 0, and above 0 for the failures (else it is minus infinity). -/
def LimitBest (D : WatchData ι p) (v : ℝ) (β : Fin p → ℝ) : Prop :=
  Ok D 0 v β ∧ ∀ v' β', Ok D 0 v' β' → limitLik D v' β' ≤ limitLik D v β

/-- What `Ok` is at the shape 0, in the words of the page. -/
lemma ok_zero (hD : D.Legal) (v : ℝ) (β : Fin p → ℝ) :
    Ok D 0 v β ↔ 0 ≤ v ∧ (∀ i, 0 ≤ v / D.x i + β ⬝ᵥ D.z i) ∧ ∀ i ∈ D.failed, 0 < v / D.x i + β ⬝ᵥ D.z i := by
  have : ∀ i, hN D 0 v β i = v / D.x i + β ⬝ᵥ D.z i := fun i => by rw [hN, hazN, zero_sub, rpow_neg (hD.x_pos i).le, rpow_one, div_eq_mul_inv]
  simp only [Ok, this]

/-- **Theorem 14 (b)** of additive_weibull.rst. Let some failure be in a balance, and let every unit have entered late. Then `ℓ₀` has a highest value `ℓ*`, reached at some `v > 0`. As the shape
goes to 0 the upper limit of the log-likelihood of a Weibull is `ℓ*`: for shapes near 0 no member is more than `η` above it, and some members come within `η` of it, for every `η > 0`. -/
theorem weibull_near_zero_limit (hD : D.Legal) (he : ∀ i, 0 < D.e i) {f : ι} (hf : f ∈ D.failed) {Bf : Finset ι} {w : ι → ℝ} (hb : Balance D Bf w) (hm : f ∈ Bf) {xb : ℝ}
    (hxb : 0 < xb) : ∃ v β, 0 < v ∧ LimitBest D v β ∧
      (∀ η > 0, ∃ ε, 0 < ε ∧ ∀ s, 0 < s → s ≤ ε → ∀ t, 0 < t → ∀ β', D.Finite (weib xb s t) β' → D.logLik (weib xb s t) β' ≤ limitLik D v β + η) ∧
      ∀ η > 0, ∀ ε > 0, ∃ s, 0 < s ∧ s ≤ ε ∧ ∃ t, 0 < t ∧ ∃ β', D.Finite (weib xb s t) β' ∧ limitLik D v β - η < D.logLik (weib xb s t) β' := by
  set M := next D 0 1 0 with hM
  -- the closed and bounded sets of the points above a level
  have sets : ∀ M, ∃ S : Set (ℝ × ℝ × (Fin p → ℝ)), IsCompact S ∧ (∀ y ∈ S, y.1 ∈ Icc (0 : ℝ) (1 / 2) ∧ 0 < y.2.1 ∧ ∀ i, 0 ≤ hN D y.1 y.2.1 y.2.2 i) ∧
      ∀ s ∈ Icc (0 : ℝ) (1 / 2), ∀ v β, Ok D s v β → M ≤ next D s v β → ∃ β', (∀ i, β' ⬝ᵥ D.z i = β ⬝ᵥ D.z i) ∧ (s, v, β') ∈ S := fun M => by
    obtain ⟨v₁, v₂, K, v10, h⟩ := level_next hD he hf hb hm M
    refine ⟨(Icc (0 : ℝ) (1 / 2) ×ˢ (Icc v₁ v₂ ×ˢ Metric.closedBall 0 K)) ∩ ⋂ i, {y | 0 ≤ hN D y.1 y.2.1 y.2.2 i}, ?_, fun y hy => ?_, fun s hs v β h1 h2 => ?_⟩
    · exact (isCompact_Icc.prod (isCompact_Icc.prod (isCompact_closedBall _ _))).inter_right (isClosed_iInter fun i => isClosed_le continuous_const (hN_cont hD i))
    · exact ⟨hy.1.1, v10.trans_le hy.1.2.1.1, fun i => mem_iInter.1 hy.2 i⟩
    · obtain ⟨a, b, β', c, d⟩ := h s hs v β h1 h2
      exact ⟨β', c, ⟨hs, ⟨a, b⟩, mem_closedBall_zero_iff.2 d⟩, mem_iInter.2 fun i => ((next_congr c).2.2 h1).2.1 i⟩
  have posF : ∀ y : ℝ × ℝ × (Fin p → ℝ), (∀ i, 0 ≤ hN D y.1 y.2.1 y.2.2 i) → 0 < likN D y → ∀ i ∈ D.failed, 0 < hN D y.1 y.2.1 y.2.2 i := fun y h0 h i hi => by
    refine (h0 i).lt_of_ne fun h1 => ?_
    rw [likN, Finset.prod_eq_zero hi, zero_mul] at h
    · exact lt_irrefl _ h
    · rw [← h1, zero_rpow (hD.n_pos i).ne']
  -- the highest value of `ℓ₀`
  obtain ⟨S, cS, inS, coS⟩ := sets M
  have cS0 : IsCompact (S ∩ {y | y.1 = 0}) := cS.inter_right (isClosed_eq continuous_fst continuous_const)
  obtain ⟨β₁, hβ₁, m₁⟩ := coS 0 ⟨le_rfl, by norm_num⟩ 1 0 (ok_one hD 0) le_rfl
  obtain ⟨⟨s, v, β⟩, ⟨hy, hs⟩, hmax⟩ := cS0.exists_isMaxOn ⟨_, m₁, rfl⟩ (likN_cont hD).continuousOn
  have s0 : s = 0 := hs
  subst s0
  obtain ⟨-, v0, hh⟩ := inS _ hy
  have big : exp M ≤ likN D (0, v, β) := by
    have := hmax ⟨m₁, rfl⟩
    rwa [mem_setOf_eq, likN_eq ((next_congr hβ₁).2.2 (ok_one hD 0)).2.2, (next_congr hβ₁).1] at this
  have hF := posF _ hh ((exp_pos _).trans_le big)
  have okv : Ok D 0 v β := ⟨v0.le, hh, hF⟩
  rw [likN_eq hF, exp_le_exp] at big
  have best : ∀ v' β', Ok D 0 v' β' → next D 0 v' β' ≤ next D 0 v β := fun v' β' h => by
    rcases le_total M (next D 0 v' β') with h1 | h1
    · obtain ⟨β'', c, d⟩ := coS 0 ⟨le_rfl, by norm_num⟩ v' β' h h1
      have := hmax ⟨d, rfl⟩
      rw [mem_setOf_eq, likN_eq ((next_congr c).2.2 h).2.2, likN_eq hF, exp_le_exp, (next_congr c).1] at this
      exact this
    · exact h1.trans big
  refine ⟨v, β, v0, ⟨okv, fun v' β' h => by rw [← next_zero hD he, ← next_zero hD he]; exact best v' β' h⟩, fun η η0 => ?_, fun η η0 ε ε0 => ?_⟩
  · -- the points that are more than `η` above `ℓ*`: the least shape of them is above 0
    rw [← next_zero hD he]
    obtain ⟨S', cS', inS', coS'⟩ := sets (next D 0 v β + η)
    have cZ : IsCompact (S' ∩ {y | exp (next D 0 v β + η) ≤ likN D y}) := cS'.inter_right (isClosed_le continuous_const (likN_cont hD))
    have inZ : ∀ s, 0 < s → s ≤ 1 / 2 → ∀ v' β', Ok D s v' β' → next D 0 v β + η ≤ next D s v' β' → ∃ β'', (s, v', β'') ∈ S' ∩ {y | exp (next D 0 v β + η) ≤ likN D y} :=
      fun s hs hs2 v' β' h h1 => by
        obtain ⟨β'', c, d⟩ := coS' s ⟨hs.le, hs2⟩ v' β' h h1
        refine ⟨β'', d, ?_⟩
        rw [mem_setOf_eq, likN_eq ((next_congr c).2.2 h).2.2, (next_congr c).1]; exact exp_le_exp.2 h1
    rcases (S' ∩ {y | exp (next D 0 v β + η) ≤ likN D y}).eq_empty_or_nonempty with e | ne
    · refine ⟨1 / 2, by norm_num, fun s hs hs2 t ht β' h => ?_⟩
      obtain ⟨a, b⟩ := weib_next hD he hxb hs (by linarith) ht β'
      rw [a]
      by_contra hc
      obtain ⟨β'', d⟩ := inZ s hs hs2 _ β' (b.1 h) (not_le.1 hc).le
      rw [e] at d; exact d.elim
    · obtain ⟨y, hyZ, hymin⟩ := cZ.exists_isMinOn ne continuous_fst.continuousOn
      obtain ⟨hy1, hy2, hy3⟩ := inS' y hyZ.1
      have y0 : 0 < y.1 := by
        refine hy1.1.lt_of_ne fun h0 => ?_
        have hF' := posF y hy3 ((exp_pos _).trans_le hyZ.2)
        have hv' : Ok D 0 y.2.1 y.2.2 := by rw [← h0] at hy3 hF'; exact ⟨hy2.le, hy3, hF'⟩
        have e : y = (0, y.2.1, y.2.2) := by rw [h0]
        have := hyZ.2
        rw [e, mem_setOf_eq, likN_eq hv'.2.2, exp_le_exp] at this
        linarith [best _ _ hv']
      refine ⟨min (1 / 2) (y.1 / 2), by positivity, fun s hs hs2 t ht β' h => ?_⟩
      have s2 := hs2.trans (min_le_left _ _)
      have s3 := hs2.trans (min_le_right _ _)
      obtain ⟨a, b⟩ := weib_next hD he hxb hs (by linarith) ht β'
      rw [a]
      by_contra hc
      obtain ⟨β'', d⟩ := inZ s hs s2 _ β' (b.1 h) (not_le.1 hc).le
      have := hymin d
      simp only [mem_setOf_eq] at this
      linarith
  · -- a point on the way from the best one to `(1, 0)`, where every hazard is above 0, and then a shape near 0
    rw [← next_zero hD he]
    have hz : ∀ (θ : ℝ) i, hN D 0 ((1 - θ) * v + θ) ((1 - θ) • β) i = (1 - θ) * hN D 0 v β i + θ * hN D 0 1 0 i := fun θ i => by
      simp only [hN, smul_dotProduct, smul_eq_mul, zero_dotProduct]; ring
    have gz : ∀ (θ : ℝ) i, gN D 0 ((1 - θ) * v + θ) ((1 - θ) • β) i = (1 - θ) * gN D 0 v β i + θ * gN D 0 1 0 i := fun θ i => by
      simp only [gN, smul_dotProduct, smul_eq_mul, zero_dotProduct]; ring
    have conc : ∀ θ, 0 < θ → θ < 1 → (1 - θ) * next D 0 v β + θ * M ≤ next D 0 ((1 - θ) * v + θ) ((1 - θ) • β) := fun θ t0 t1 => by
      rw [hM, next_eq, next_eq, next_eq]
      have a : ∑ i ∈ D.failed, ((1 - θ) * (D.n i * log (hN D 0 v β i)) + θ * (D.n i * log (hN D 0 1 0 i))) ≤ ∑ i ∈ D.failed, D.n i * log (hN D 0 ((1 - θ) * v + θ) ((1 - θ) • β) i) :=
        Finset.sum_le_sum fun i hi => by
          have := strictConcaveOn_log_Ioi.concaveOn.2 (show hN D 0 v β i ∈ Ioi 0 from hF i hi) (show hN D 0 1 0 i ∈ Ioi 0 from (ok_one hD 0).2.2 i hi) (sub_pos.2 t1).le t0.le (by ring)
          rw [hz]
          simp only [smul_eq_mul] at this
          refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left this (hD.n_pos i).le)
          ring
      have b : ∑ i, D.n i * gN D 0 ((1 - θ) * v + θ) ((1 - θ) • β) i = (1 - θ) * ∑ i, D.n i * gN D 0 v β i + θ * ∑ i, D.n i * gN D 0 1 0 i := by
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun i _ => by rw [gz]; ring
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at a
      rw [b]; linarith
    obtain ⟨θ, t0, t1, ht⟩ : ∃ θ, 0 < θ ∧ θ < 1 ∧ next D 0 v β - η / 2 ≤ (1 - θ) * next D 0 v β + θ * M := by
      set d := |next D 0 v β - M| with hd
      refine ⟨η / (2 * (d + η + 1)), by positivity, by rw [div_lt_one (by positivity)]; linarith [abs_nonneg (next D 0 v β - M)], ?_⟩
      have a := le_abs_self (next D 0 v β - M)
      have dp : 0 < d + η + 1 := by have := abs_nonneg (next D 0 v β - M); linarith
      have b : η / (2 * (d + η + 1)) * (next D 0 v β - M) ≤ η / 2 := by
        calc _ ≤ η / (2 * (d + η + 1)) * (d + η + 1) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
          _ = η / 2 := by field_simp
      linarith
    set v' := (1 - θ) * v + θ with hv'
    set β' := (1 - θ) • β with hβ'
    have v'0 : 0 < v' := by have := mul_nonneg (sub_pos.2 t1).le v0.le; linarith
    have hpos : ∀ i, 0 < hN D 0 v' β' i := fun i => by
      rw [hz]
      have a := mul_nonneg (sub_pos.2 t1).le (hh i)
      have b : 0 < hN D 0 1 0 i := by rw [hN, one_mul, zero_dotProduct, add_zero]; exact hazN_pos hD 0 i
      have := mul_pos t0 b
      simp only at a
      linarith
    have cs : ∀ i, Continuous fun s => hN D s v' β' i := fun i => hN_cont_s hD v' β' i
    have ev1 : ∀ᶠ s in 𝓝 (0 : ℝ), ∀ i, 0 < hN D s v' β' i := eventually_all.2 fun i => (cs i).continuousAt.eventually_const_lt (hpos i)
    have ev2 : ∀ᶠ s in 𝓝 (0 : ℝ), next D 0 v β - η < next D s v' β' := by
      have cn := next_cont_at hD hpos
      exact cn.eventually_const_lt (by linarith [conc θ t0 t1])
    obtain ⟨δ, δ0, hδ⟩ := Metric.eventually_nhds_iff.1 (ev1.and ev2)
    set s := min (min ε (1 / 2)) (δ / 2) with hs
    have s0 : 0 < s := by positivity
    have s1 : s ≤ ε := (min_le_left _ _).trans (min_le_left _ _)
    have s2 : s ≤ 1 / 2 := (min_le_left _ _).trans (min_le_right _ _)
    have s3 : s ≤ δ / 2 := min_le_right _ _
    clear_value s v' β'
    obtain ⟨a, b⟩ := hδ (y := s) (by rw [dist_zero_right, Real.norm_of_nonneg s0.le]; linarith)
    have xs := rpow_pos_of_pos hxb s
    have t0' : 0 < v' * xb ^ s / s := by positivity
    obtain ⟨c, d⟩ := weib_next hD he hxb s0 (by linarith) t0' β'
    rw [member_of hxb s0] at c d
    refine ⟨s, s0, s1, v' * xb ^ s / s, t0', β', d.2 ⟨v'0.le, fun i => (a i).le, fun i _ => a i⟩, ?_⟩
    rw [c]; exact b

/-- **Theorem 14 (b)**, its last claim: no Weibull has the hazard `v / x`, `v > 0`, at all ages. -/
theorem weibull_not_reciprocal {xb s t v : ℝ} (hxb : 0 < xb) (hs : 0 < s) (ht : 0 < t) : ¬ ∀ x, 0 < x → (weib xb s t).haz x = v / x := by
  intro h
  have h1 := h xb hxb
  have h2 := h (2 * xb) (by positivity)
  have e : 2 * xb / xb = 2 := by field_simp
  simp only [weib, div_self hxb.ne', one_rpow, e] at h1 h2
  have h3 : (1 : ℝ) < 2 ^ s := one_lt_rpow (by norm_num) hs
  field_simp at h1 h2
  nlinarith [mul_pos ht hs]

/-! ### Theorem 15 (c) -/

/-- **Theorem 15 (c)** of additive_weibull.rst. Let no combination of the covariates be 0 for every unit, `k` be seen last, `J` early, and let every unit have entered late. Then a Weibull has a
highest point if and only if some member is at `ℓ*`, the highest value of `ℓ₀`, or above it. -/
theorem weibull_highest_late (hD : D.Legal) (hI : D.Independent) (he : ∀ i, 0 < D.e i) {B : Finset ι} {w : ι → ℝ} {k : ι} {J : Finset ι} {Bf : ι → Finset ι} {v : ι → ι → ℝ}
    (h : Late D B w k J Bf v) {xb : ℝ} (hxb : 0 < xb) :
    ∃ v₀ β₀, LimitBest D v₀ β₀ ∧ (WeibullBest D xb ↔ ∃ s t β, 0 < s ∧ 0 < t ∧ D.Finite (weib xb s t) β ∧ limitLik D v₀ β₀ ≤ D.logLik (weib xb s t) β) := by
  obtain ⟨f, hf⟩ := h.some
  obtain ⟨v₀, β₀, -, hb, up, low⟩ := weibull_near_zero_limit hD he (h.sub hf) (h.balf f hf) (h.memf f hf) hxb
  refine ⟨v₀, β₀, hb, ⟨fun ⟨s, hs, t, ht, β, hβ, best⟩ => ⟨s, t, β, hs, ht, hβ, ?_⟩, fun ⟨s, t, β, hs, ht, hβ, hge⟩ => ?_⟩⟩
  · refine le_of_forall_pos_lt_add fun η η0 => ?_
    obtain ⟨s', s0, -, t', t0, β', a, b⟩ := low η η0 1 one_pos
    linarith [best s' s0 t' t0 β' a]
  · by_cases hx : ∃ s t β, 0 < s ∧ 0 < t ∧ D.Finite (weib xb s t) β ∧ limitLik D v₀ β₀ < D.logLik (weib xb s t) β
    · -- some member is above the limit: far out and near 0 all are lower than it
      obtain ⟨s₁, t₁, β₁, s0, t0, hβ₁, hgt⟩ := hx
      obtain ⟨ε, ε0, hε⟩ := up ((D.logLik (weib xb s₁ t₁) β₁ - limitLik D v₀ β₀) / 2) (by linarith)
      obtain ⟨S, S1, hS⟩ := weibull_up_low h hD hxb (D.logLik (weib xb s₁ t₁) β₁)
      have in1 : ε < s₁ := by
        by_contra hc; linarith [hε s₁ s0 (not_lt.1 hc) t₁ t0 β₁ hβ₁]
      have in2 : s₁ < S := by
        by_contra hc; exact lt_irrefl _ (hS s₁ (not_lt.1 hc) t₁ t0 β₁ hβ₁)
      obtain ⟨s', hs', t', ht', β', hβ', best⟩ := best_on_range (weib_range (lo := ε) (hi := S) hxb ε0) hD hI (h.sub hf) (h.balf f hf) (h.memf f hf) ⟨s₁, in1.le, in2.le⟩
      have ge := best s₁ ⟨in1.le, in2.le⟩ t₁ t0 β₁ hβ₁
      refine ⟨s', ε0.trans_le hs'.1, t', ht', β', hβ', fun s'' hs'' t'' ht'' β'' hβ'' => ?_⟩
      rcases le_total s'' ε with h1 | h1
      · linarith [hε s'' hs'' h1 t'' ht'' β'' hβ'']
      rcases le_total S s'' with h2 | h2
      · exact (hS s'' h2 t'' ht'' β'' hβ'').le.trans ge
      · exact best s'' ⟨h1, h2⟩ t'' ht'' β'' hβ''
    · push Not at hx
      exact ⟨s, hs, t, ht, β, hβ, fun s' hs' t' ht' β' hβ' => (hx s' t' β' hs' ht' hβ').trans hge⟩

end Surpyval.AdditiveWeibullNearZero

#print axioms Surpyval.AdditiveWeibullNearZero.weibull_near_zero_limit
#print axioms Surpyval.AdditiveWeibullNearZero.weibull_not_reciprocal
#print axioms Surpyval.AdditiveWeibullNearZero.weibull_highest_late
