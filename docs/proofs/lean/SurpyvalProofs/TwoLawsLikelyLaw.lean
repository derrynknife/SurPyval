import SurpyvalProofs.TwoLawsLikelyNormal

/-!
# The large-sample law of maximum likelihood for a LogLogistic regression

The end of the proof of `TwoLawsLikelyNormal.lean`: the laws of large numbers that are needed, and the theorem.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory Matrix
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.TwoLawsSample Surpyval.TwoLawsMeans
open Surpyval.TwoLawsNormal Surpyval.TwoLawsInfinite Surpyval.TwoLawsKappa Surpyval.TwoLawsScore
open Surpyval.TwoLawsMostLikely Surpyval.TwoLawsLikelyNear Surpyval.TwoLawsMeansNormal
open Surpyval.TwoLawsLikelyNormal

namespace Surpyval.TwoLawsLikelyLaw

variable {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] {Pr : Measure Ω} [IsProbabilityMeasure Pr]
  {P' : Measure Ω'} [IsProbabilityMeasure P'] {p : ℕ} {T : ℕ → Ω → ℝ} {Z : ℕ → Ω → Fin p → ℝ}
  {alpha beta : ℝ}

section numbers
variable (h : RandomSample Pr T Z) (ha : 0 < alpha) (hb : 0 < beta) (hl : IsLogLogistic Pr (T 0) alpha beta)
include h ha hb hl

/-- the law of large numbers for a number of the standard age times one of the covariates -/
lemma mean_times {f : ℝ → ℝ} (hf : Measurable f) (hf2 : MemLp (fun ω => f (std alpha beta (T 0 ω))) 2 Pr)
    {g : (Fin p → ℝ) → ℝ} (hg : Measurable g) (hgb : ∃ M : ℝ, ∀ᵐ ω ∂Pr, ‖g (Z 0 ω)‖ ≤ M) :
    ∀ᵐ ω ∂Pr, Tendsto (meanOf fun k => f (std alpha beta (T k ω)) * g (Z k ω)) atTop
      (𝓝 ((∫ ω, f (std alpha beta (T 0 ω)) ∂Pr) * ∫ ω, g (Z 0 ω) ∂Pr)) := by
  obtain ⟨k1, k2⟩ := noise_times h (e := fun t => f (std alpha beta t)) (hf.comp std_meas) hf2 hg hgb
  have h1 := large_numbers h (f := fun y => f (std alpha beta y.2) * g y.1)
    (((hf.comp std_meas).comp measurable_snd).mul (hg.comp measurable_fst)) (k1.integrable (by norm_num))
  rwa [k2] at h1

lemma psi_two : MemLp (fun ω => psi (std alpha beta (T 0 ω))) 2 Pr :=
  two_of_le h ha hb hl psi_meas (c := 1) fun w => by
    have := psi_le w; have := abs_nonneg w; linarith

lemma om_two : MemLp (fun ω => om (std alpha beta (T 0 ω))) 2 Pr :=
  two_of_le h ha hb hl om_meas (c := 1) fun w => by
    rw [abs_of_pos (om_pos w)]; have := om_le w; have := abs_nonneg w; linarith

lemma omw_two : MemLp (fun ω => om (std alpha beta (T 0 ω)) * std alpha beta (T 0 ω)) 2 Pr :=
  two_of_le h ha hb hl (f := fun w => om w * w) (om_meas.mul measurable_id) (c := 1) fun w => by
    rw [abs_mul, abs_of_pos (om_pos w)]
    have := mul_le_mul_of_nonneg_right (om_le w) (abs_nonneg w); linarith

lemma side_two : MemLp (fun ω => shapeSide beta (std alpha beta (T 0 ω))) 2 Pr := by
  refine two_of_le h ha hb hl (by unfold shapeSide; have := psi_meas; fun_prop) (c := 1 / beta) fun w => ?_
  rw [shapeSide, abs_div, abs_of_pos hb, div_eq_inv_mul, one_div]
  gcongr
  refine (abs_add_le _ _).trans ?_
  rw [abs_one, abs_mul]
  have := mul_le_mul_of_nonneg_right (psi_le w) (abs_nonneg w); linarith

lemma psi_zero : ∫ ω, psi (std alpha beta (T 0 ω)) ∂Pr = 0 := (mean_std h ha hb hl psi_meas).2.trans psi_mean

lemma psi_sq : ∫ ω, psi (std alpha beta (T 0 ω)) ^ 2 ∂Pr = 1 / 3 :=
  (mean_std h ha hb hl (f := fun w => psi w ^ 2) (psi_meas.pow_const 2)).2.trans psi_sq_mean

lemma om_third : ∫ ω, om (std alpha beta (T 0 ω)) ∂Pr = 1 / 3 := (mean_std h ha hb hl om_meas).2.trans om_mean

lemma side_zero : ∫ ω, shapeSide beta (std alpha beta (T 0 ω)) ∂Pr = 0 := by
  obtain ⟨i1, e1⟩ := mean_std h ha hb hl (f := fun w => w * psi w) (measurable_id.mul psi_meas)
  have h1 := i1.mpr w_psi_mean.1
  have h2 := e1.trans w_psi_mean.2
  have h3 : (fun ω => shapeSide beta (std alpha beta (T 0 ω))) = fun ω =>
      1 / beta * (1 + std alpha beta (T 0 ω) * psi (std alpha beta (T 0 ω))) := by
    funext ω; rw [shapeSide]; ring
  rw [h3, integral_const_mul, integral_add (integrable_const _) h1, h2]; simp

end numbers

lemma ageAt_from (hb : 0 < beta) (ha : 0 < alpha) (gam : Fin p → ℝ) {ω : Ω} (hT : ∀ k, 0 < T k ω) :
    (fun k => ageAt gam T Z k ω) =
      ageFrom (Fin.cons (log alpha) gam) beta (fun k => std alpha beta (T k ω)) fun k => Z k ω := by
  funext k
  have h3 : withOne (Z k ω) ⬝ᵥ (Fin.cons (log alpha) gam : Fin (p + 1) → ℝ) = log alpha + gam ⬝ᵥ Z k ω := by
    simp [withOne, dotProduct, Fin.sum_univ_succ, mul_comm]
  have h4 : log alpha + gam ⬝ᵥ Z k ω + std alpha beta (T k ω) / beta = gam ⬝ᵥ Z k ω + log (T k ω) := by
    rw [std]; field_simp; ring
  rw [ageAt, ageFrom, h3, h4, exp_add, exp_log (hT k)]

/-- the matrix that holds the distance, for the first `N` units -/
noncomputable def heldFirst (beta M : ℝ) (w : ℕ → ℝ) (z : ℕ → Fin p → ℝ) (N : ℕ) :
    Matrix (Fin (p + 2)) (Fin (p + 2)) ℝ := fun i j =>
  meanOf (fun k => weight p beta M (w k) * rowOf beta (z k, w k) i * rowOf beta (z k, w k) j) N +
    if i = 0 ∧ j = 0 then own beta else 0

lemma heldFirst_form (beta M : ℝ) (w : ℕ → ℝ) (z : ℕ → Fin p → ℝ) (N : ℕ) (v : Fin (p + 2) → ℝ) :
    v ⬝ᵥ heldFirst beta M w z N *ᵥ v =
      meanOf (fun k => weight p beta M (w k) * (rowOf beta (z k, w k) ⬝ᵥ v) ^ 2) N + own beta * v 0 ^ 2 := by
  simp only [mix_sq]
  rw [meanOf_sum]
  have h2 : own beta * v 0 ^ 2 = ∑ i, ∑ j, v i * v j * if i = 0 ∧ j = 0 then own beta else 0 := by
    rw [Finset.sum_eq_single 0 (fun i _ hi => by simp [hi]) (by simp),
      Finset.sum_eq_single 0 (fun j _ hj => by simp [hj]) (by simp)]
    simp; ring
  rw [h2, ← Finset.sum_add_distrib, dotProduct]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [meanOf_sum, mulVec, dotProduct, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => by rw [meanOf_mul, heldFirst]; ring

/-- **Theorem 5** of regressions_by_moments_two_laws.rst, maximum likelihood for a LogLogistic: `√N` times the
error of the coefficients goes in law to a normal one with the mean 0 and the variance matrix `3 / beta² C⁻¹`.
`(hat N, shape N)` is any most likely LogLogistic regression for the first `N` units. -/
theorem two_laws_likely_loglogistic (h : RandomSample Pr T Z) (ha : 0 < alpha) (hb : 0 < beta)
    (hl : IsLogLogistic Pr (T 0) alpha beta) (gam : Fin p → ℝ) {hat : ℕ → Ω → Fin (p + 1) → ℝ}
    {shape : ℕ → Ω → ℝ} (hmeas : ∀ N, AEMeasurable (hat N) Pr) (hmeas' : ∀ N, AEMeasurable (shape N) Pr)
    (hpos : ∀ N, ∀ᵐ ω ∂Pr, 0 < shape N ω)
    (hs : ∀ᵐ ω ∂Pr, ∀ᶠ N in atTop,
      MostLikely (fun k => ageAt gam T Z k ω) (fun k => Z k ω) N (hat N ω) (shape N ω))
    {Y : Ω' → EuclideanSpace ℝ (Fin p)}
    (hY : HasLaw Y (multivariateGaussian 0 ((3 / beta ^ 2) • (spreadOf Pr Z)⁻¹)) P') :
    TendstoInDistribution (fun (N : ℕ) ω => √N • WithLp.toLp 2 fun j => hat N ω (Fin.succ j) - gam j)
      atTop Y (fun _ => Pr) P' := by
  obtain ⟨M, hMall⟩ := all_bounded h
  have hM : 0 ≤ M := by
    obtain ⟨ω, hω⟩ := hMall.exists
    exact (abs_nonneg _).trans (hω 0 0)
  have hM0 : ∀ᵐ ω ∂Pr, ∀ i, |withOne (Z 0 ω) i| ≤ M := hMall.mono fun ω hω => hω 0
  have hTall := all_units h (q := fun y => 0 < y.2) (measurableSet_lt measurable_const measurable_snd) h.pos
  set truth : Fin (p + 1) → ℝ := Fin.cons (log alpha) gam with htruth
  set m1 := ∫ ω, om (std alpha beta (T 0 ω)) * std alpha beta (T 0 ω) ∂Pr with hm1
  -- the laws of large numbers
  have hu1 : ∀ i, ∃ M : ℝ, ∀ᵐ ω ∂Pr, ‖withOne (Z 0 ω) i‖ ≤ M := fun i => ⟨M, hM0.mono fun ω hω => hω i⟩
  have hu2 : ∀ i j, ∃ M : ℝ, ∀ᵐ ω ∂Pr, ‖withOne (Z 0 ω) i * withOne (Z 0 ω) j‖ ≤ M := fun i j =>
    ⟨M * M, hM0.mono fun ω hω => by
      rw [norm_mul]; exact mul_le_mul (hω i) (hω j) (norm_nonneg _) hM⟩
  have L1 : ∀ᵐ ω ∂Pr, ∀ i j, Tendsto (meanOf fun k => om (std alpha beta (T k ω)) *
      withOne (Z k ω) i * withOne (Z k ω) j) atTop (𝓝 (1 / 3 * second Pr Z i j)) := by
    refine ae_all_iff.mpr fun i => ae_all_iff.mpr fun j => ?_
    have := mean_times h ha hb hl om_meas (om_two h ha hb hl)
      (g := fun z => withOne z i * withOne z j) ((measurable_one i).mul (measurable_one j)) (hu2 i j)
    rw [om_third h ha hb hl] at this
    filter_upwards [this] with ω hω
    show Tendsto _ _ (𝓝 (1 / 3 * ∫ ω, withOne (Z 0 ω) i * withOne (Z 0 ω) j ∂Pr))
    simpa only [mul_assoc] using hω
  have L2 : ∀ᵐ ω ∂Pr, ∀ i, Tendsto (meanOf fun k => om (std alpha beta (T k ω)) * std alpha beta (T k ω) *
      withOne (Z k ω) i) atTop (𝓝 (m1 * second Pr Z i 0)) := by
    refine ae_all_iff.mpr fun i => ?_
    have h1 := mean_times h ha hb hl (f := fun w => om w * w) (om_meas.mul measurable_id)
      (omw_two h ha hb hl) (measurable_one i) (hu1 i)
    have h2 : second Pr Z i 0 = ∫ ω, withOne (Z 0 ω) i ∂Pr := by simp [second, withOne]
    rw [h2]; exact h1
  have L3 : ∀ᵐ ω ∂Pr, ∀ i, Tendsto (meanOf fun k => psi (std alpha beta (T k ω)) * withOne (Z k ω) i) atTop
      (𝓝 0) := by
    refine ae_all_iff.mpr fun i => ?_
    have h1 := mean_times h ha hb hl psi_meas (psi_two h ha hb hl) (measurable_one i) (hu1 i)
    rwa [psi_zero h ha hb hl, zero_mul] at h1
  have L4 : ∀ᵐ ω ∂Pr, Tendsto (meanOf fun k => shapeSide beta (std alpha beta (T k ω))) atTop (𝓝 0) := by
    have hf : Measurable (shapeSide beta) := by unfold shapeSide; have := psi_meas; fun_prop
    have h1 := large_numbers h (f := fun y => shapeSide beta (std alpha beta y.2))
      ((hf.comp std_meas).comp measurable_snd) ((side_two h ha hb hl).integrable (by norm_num))
    rwa [side_zero h ha hb hl] at h1
  have L5 : ∀ᵐ ω ∂Pr, Tendsto (meanOf fun k => sizeOf' p beta M (std alpha beta (T k ω)) ^ 2) atTop
      (𝓝 (∫ ω, sizeOf' p beta M (std alpha beta (T 0 ω)) ^ 2 ∂Pr)) := by
    have hf : Measurable fun u => sizeOf' p beta M u ^ 2 := by unfold sizeOf'; fun_prop
    exact large_numbers h (f := fun y => sizeOf' p beta M (std alpha beta y.2) ^ 2)
      ((hf.comp std_meas).comp measurable_snd) (size_two h ha hb hl hM).integrable_sq
  have L6 : ∀ᵐ ω ∂Pr, ∀ i j, Tendsto (fun N => meanOf (fun k => weight p beta M (std alpha beta (T k ω)) *
      rowOf beta (Z k ω, std alpha beta (T k ω)) i * rowOf beta (Z k ω, std alpha beta (T k ω)) j) N +
        if i = 0 ∧ j = 0 then own beta else 0) atTop (𝓝 (heldBy Pr T Z alpha beta M i j)) := by
    refine ae_all_iff.mpr fun i => ae_all_iff.mpr fun j => ?_
    have h1 : Measurable fun y : (Fin p → ℝ) × ℝ => (y.1, std alpha beta y.2) :=
      measurable_fst.prodMk (std_meas.comp measurable_snd)
    have h2 := large_numbers h (f := fun y => weight p beta M (std alpha beta y.2) *
      rowOf beta (y.1, std alpha beta y.2) i * rowOf beta (y.1, std alpha beta y.2) j)
      ((((weight_meas M).comp (std_meas.comp measurable_snd)).mul ((row_meas i).comp h1)).mul
        ((row_meas j).comp h1)) (entry_int h ha hb hl hM hM0 i j)
    filter_upwards [h2] with ω hω using hω.add_const _
  -- the noise, and the error that goes with it
  set e : ℝ → ℝ := fun t => -(3 / beta) * psi (std alpha beta t) with he
  have he1 : Measurable e := (psi_meas.comp std_meas).const_mul _
  have he2 : MemLp (fun ω => e (T 0 ω)) 2 Pr := (psi_two h ha hb hl).const_mul _
  have he0 : ∫ ω, e (T 0 ω) ∂Pr = 0 := by
    simp only [he]; rw [integral_const_mul, psi_zero h ha hb hl, mul_zero]
  have hek : ∫ ω, e (T 0 ω) ^ 2 ∂Pr = 3 / beta ^ 2 := by
    simp only [he, mul_pow]; rw [integral_const_mul, psi_sq h ha hb hl]; field_simp
  set f : ℝ → ℝ := fun t => shapeSide beta (std alpha beta t) with hf
  have hf1 : Measurable f := by
    have : Measurable (shapeSide beta) := by unfold shapeSide; have := psi_meas; fun_prop
    exact this.comp std_meas
  let q : ℕ → Ω → ℝ := fun N ω => shape N ω - beta
  let g : ℕ → Ω → Fin (p + 1) → ℝ := fun N ω => shape N ω • (hat N ω - truth)
  let d : ℕ → Ω → Fin (p + 1) → ℝ := fun N ω =>
    (-(3 / beta)) • fun j => -(1 / 3 * g N ω j) + if j = 0 then q N ω / beta * m1 else 0
  have mg : ∀ N, AEMeasurable (g N) Pr := fun N => (hmeas' N).smul ((hmeas N).sub_const _)
  have md : ∀ N, AEMeasurable (d N) Pr := fun N => by
    have h1 : AEMeasurable (fun ω => fun j : Fin (p + 1) => -(1 / 3 * g N ω j) +
        if j = 0 then q N ω / beta * m1 else 0) Pr := by
      refine aemeasurable_pi_iff.mpr fun j => ?_
      refine (((aemeasurable_pi_iff.mp (mg N) j).const_mul _).neg).add ?_
      by_cases hj : j = 0
      · simp only [hj, ite_true]; exact (((hmeas' N).sub_const _).div_const _).mul_const _
      · simp only [hj, ite_false]; exact aemeasurable_const
    exact h1.const_smul (-(3 / beta))
  -- what one sample gives
  have one : ∀ᵐ ω ∂Pr, Tendsto (fun N => shape N ω) atTop (𝓝 beta) ∧ ∃ s : ℕ → ℝ, Tendsto s atTop (𝓝 0) ∧
      ∀ᶠ N in atTop, ∀ i, |(second Pr Z *ᵥ d N ω) i - meanOf (fun k => side e (Z k ω, T k ω) i) N| ≤
        s N * (∑ j, |meanOf (fun k => side e (Z k ω, T k ω) j) N| + |meanOf (fun k => f (T k ω)) N|) := by
    filter_upwards [hs, hTall, hMall, L1, L2, L3, L4, L5, L6] with ω hsω hT hu l1 l2 l3 l4 l5 l6
    set w : ℕ → ℝ := fun k => std alpha beta (T k ω) with hw
    set z : ℕ → Fin p → ℝ := fun k => Z k ω with hz
    rw [ageAt_from hb ha gam hT] at hsω
    set G := slopeSize beta w z with hG
    have hG0 : Tendsto G atTop (𝓝 0) := by
      have h1 := (tendsto_finsetSum Finset.univ fun i (_ : i ∈ Finset.univ) => (l3 i).abs).add l4.abs
      simp only [abs_zero, Finset.sum_const_zero, add_zero] at h1
      exact h1
    obtain ⟨l, hl0, hbend⟩ := bend_at_last (held_posDef h ha hb hl hM hM0)
      (A := heldFirst beta M w z) l6
    set D : ℕ → ℝ := fun N => ‖(Fin.cons (q N ω) (g N ω) : Fin (p + 2) → ℝ)‖ with hD
    have hDle : ∀ᶠ N in atTop, D N ≤ 2 / l * G N := by
      filter_upwards [hsω, hbend, hG0.eventually (ge_mem_nhds (half_pos hl0)), eventually_gt_atTop 0]
        with N h1 h2 h3 h4
      obtain ⟨k1, k2⟩ := slopes_zero hb h1
      refine distance_le h4 hb (by have := h1.1; show 0 < beta + (shape N ω - beta); linarith) hu k1 k2 hl0
        (fun v => ?_) h3
      have := h2 v
      rwa [heldFirst_form] at this
    have hD0 : Tendsto D atTop (𝓝 0) := by
      refine squeeze_zero' (Eventually.of_forall fun N => norm_nonneg _) hDle ?_
      simpa using hG0.const_mul (2 / l)
    refine ⟨?_, ?_⟩
    · rw [tendsto_iff_norm_sub_tendsto_zero]
      exact squeeze_zero (fun N => norm_nonneg _) (fun N => (cons_le (q N ω) (g N ω)).1) hD0
    -- how far the means are from their limits
    set c : ℕ → ℝ := fun N => ∑ i, ∑ j, |meanOf (fun k => om (w k) * withOne (z k) i * withOne (z k) j) N -
        1 / 3 * second Pr Z i j| + ∑ i, |meanOf (fun k => om (w k) * w k * withOne (z k) i) N -
          m1 * second Pr Z i 0| with hc
    have hc0 : Tendsto c atTop (𝓝 0) := by
      have h1 := (tendsto_finsetSum Finset.univ fun i (_ : i ∈ Finset.univ) =>
        tendsto_finsetSum Finset.univ fun j (_ : j ∈ Finset.univ) =>
          ((l1 i j).sub_const (1 / 3 * second Pr Z i j)).abs).add
        (tendsto_finsetSum Finset.univ fun i (_ : i ∈ Finset.univ) =>
          ((l2 i).sub_const (m1 * second Pr Z i 0)).abs)
      simp only [sub_self, abs_zero, Finset.sum_const_zero, add_zero] at h1
      exact h1
    have c1 : ∀ N i j, |meanOf (fun k => om (w k) * withOne (z k) i * withOne (z k) j) N -
        1 / 3 * second Pr Z i j| ≤ c N := fun N i j =>
      ((Finset.single_le_sum (f := fun j => |meanOf (fun k => om (w k) * withOne (z k) i * withOne (z k) j) N -
          1 / 3 * second Pr Z i j|) (fun _ _ => abs_nonneg _) (Finset.mem_univ j)).trans
        (Finset.single_le_sum (f := fun i => ∑ j, |meanOf (fun k => om (w k) * withOne (z k) i *
          withOne (z k) j) N - 1 / 3 * second Pr Z i j|)
          (fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _) (Finset.mem_univ i))).trans
        (le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ => abs_nonneg _))
    have c2 : ∀ N i, |meanOf (fun k => om (w k) * w k * withOne (z k) i) N - m1 * second Pr Z i 0| ≤ c N :=
      fun N i => (Finset.single_le_sum (f := fun i => |meanOf (fun k => om (w k) * w k * withOne (z k) i) N -
          m1 * second Pr Z i 0|) (fun _ _ => abs_nonneg _) (Finset.mem_univ i)).trans
        (le_add_of_nonneg_left (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _))
    set K : ℕ → ℝ := fun N => c N / beta + (p + 1) * c N + M * D N *
      meanOf (fun k => sizeOf' p beta M (w k) ^ 2) N with hK
    have hK0 : Tendsto K atTop (𝓝 0) := by
      have h1 := ((hc0.div_const beta).add (hc0.const_mul ((p : ℝ) + 1))).add ((hD0.const_mul M).mul l5)
      simpa using h1
    refine ⟨fun N => 3 / beta * (K N * (2 / l * (beta / 3 + 1))), ?_, ?_⟩
    · simpa using (hK0.mul_const (2 / l * (beta / 3 + 1))).const_mul (3 / beta)
    filter_upwards [hsω, hDle] with N h1 h2 i
    obtain ⟨k1, k2⟩ := slopes_zero hb h1
    have h3 := line_left (q := q N ω) (g := g N ω) hb hu k1 (second Pr Z) (1 / 3) m1 (c1 N) (c2 N) i
    have hE : ∀ i, meanOf (fun k => side e (Z k ω, T k ω) i) N =
        -(3 / beta) * meanOf (fun k => psi (w k) * withOne (z k) i) N := fun i => by
      rw [← meanOf_mul]; congr 1; funext k; simp only [side, he]; ring
    have h4 : (second Pr Z *ᵥ d N ω) i - meanOf (fun k => side e (Z k ω, T k ω) i) N = -(3 / beta) *
        ((second Pr Z *ᵥ fun j => -(1 / 3 * g N ω j) + if j = 0 then q N ω / beta * m1 else 0) i -
          meanOf (fun k => psi (w k) * withOne (z k) i) N) := by
      rw [hE]; simp only [d]; rw [mulVec_smul, Pi.smul_apply, smul_eq_mul]; ring
    have h5 : G N ≤ (beta / 3 + 1) * (∑ j, |meanOf (fun k => side e (Z k ω, T k ω) j) N| +
        |meanOf (fun k => f (T k ω)) N|) := by
      have h6 : ∑ j, |meanOf (fun k => side e (Z k ω, T k ω) j) N| =
          3 / beta * ∑ j, |meanOf (fun k => psi (w k) * withOne (z k) j) N| := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by
          rw [hE, abs_mul, abs_neg, abs_of_pos (by positivity : 0 < 3 / beta)]
      rw [h6, hG, slopeSize]
      set S1 := ∑ j, |meanOf (fun k => psi (w k) * withOne (z k) j) N|
      have h7 : 0 ≤ S1 := Finset.sum_nonneg fun _ _ => abs_nonneg _
      set S2 := |meanOf (fun k => shapeSide beta (w k)) N|
      have h8 : 0 ≤ S2 := abs_nonneg _
      show S1 + S2 ≤ (beta / 3 + 1) * (3 / beta * S1 + S2)
      have h9 : (beta / 3 + 1) * (3 / beta * S1 + S2) = S1 + S2 + (3 / beta * S1 + beta / 3 * S2) := by
        field_simp; ring
      rw [h9]
      have : 0 ≤ 3 / beta * S1 + beta / 3 * S2 := by positivity
      linarith
    have hK1 : 0 ≤ K N := by
      have h6 : 0 ≤ c N := (abs_nonneg _).trans (c1 N 0 0)
      have h7 : 0 ≤ meanOf (fun k => sizeOf' p beta M (w k) ^ 2) N :=
        div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg N)
      have h8 : 0 ≤ D N := norm_nonneg _
      positivity
    rw [h4, abs_mul, abs_neg, abs_of_pos (by positivity : 0 < 3 / beta)]
    calc _ ≤ 3 / beta * (K N * D N) := by gcongr
      _ ≤ 3 / beta * (K N * (2 / l * ((beta / 3 + 1) * (∑ j, |meanOf (fun k => side e (Z k ω, T k ω) j) N| +
          |meanOf (fun k => f (T k ω)) N|)))) := by
          gcongr; exact h2.trans (by gcongr)
      _ = _ := by ring
  have key := error_goes_normal_with h he1 he2 he0 hek hf1 (side_two h ha hb hl) (side_zero h ha hb hl) md
    (one.mono fun ω hω => hω.2) hY
  -- from `b (theta - truth) / beta` to `theta - truth`
  have hr : TendstoInMeasure Pr (fun N ω => beta / shape N ω) atTop fun _ => (1 : ℝ) := by
    refine tendstoInMeasure_of_tendsto_ae
      (fun N => ((hmeas' N).const_div beta).aestronglyMeasurable) ?_
    filter_upwards [one] with ω hω
    have h1 := (tendsto_const_nhds (x := beta)).div hω.1 hb.ne'
    rwa [div_self hb.ne'] at h1
  have key2 := key.continuous_comp_prodMk_of_tendstoInMeasure_const
    (g := fun y : EuclideanSpace ℝ (Fin p) × ℝ => y.2 • y.1) (by fun_prop) hr
    fun N => (hmeas' N).const_div beta
  simp only [one_smul] at key2
  refine key2.congr (fun N => ?_) (Eventually.of_forall fun _ => rfl)
  filter_upwards [hpos N] with ω hω
  rw [smul_comm]
  congr 1
  rw [← WithLp.toLp_smul]
  congr 1
  funext j
  have h1 : d N ω j.succ = -(3 / beta) * -(1 / 3 * (shape N ω * (hat N ω j.succ - gam j))) := by
    simp [d, g, htruth, Fin.succ_ne_zero]
  rw [Pi.smul_apply, smul_eq_mul, h1]
  field_simp

end Surpyval.TwoLawsLikelyLaw

#print axioms Surpyval.TwoLawsLikelyLaw.two_laws_likely_loglogistic
