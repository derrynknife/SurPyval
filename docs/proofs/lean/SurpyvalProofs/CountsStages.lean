import Mathlib

/-!
# The Hypoexponential: a life of stages one after the other

Definitions for **Theorems 9 to 12** of `docs/proofs/counts.rst`, and how they go with the parameters. A life is `∑ m i * E i`, with `m i` the mean of stage `i` (1 over its rate) and `E i` independent Exponentials of rate 1. `m i = 0` is allowed here: that stage takes no time.

* `standard k`: volume where every `E i` is above 0; with `exp (- total e)` it is the law of the `E i` (`standard_one`).
* `failBy m x`: the chance to have failed by the age `x`. `density m x`: its slope (`failBy_deriv`). It is written without choosing a stage: `density m x = E[(k - ∑ E i); life ≤ x] / x`, which is the slope of the scale.
* `below_continuous`: both are continuous in `m`, also where some `m i` are 0, and also at `m = 0`; `below_far`: both tend to 0 where some `m i → ∞`.
* `failBy_drop`: a stage that takes no time can be left out.
-/

open Real Set Filter Topology MeasureTheory Pointwise

namespace Surpyval.CountsStages

variable {k : ℕ}

/-- Volume on the points with all coordinates above 0. -/
noncomputable def standard (k : ℕ) : Measure (Fin k → ℝ) := Measure.pi fun _ => volume.restrict (Ioi 0)

instance : SigmaFinite (standard k) := by unfold standard; infer_instance

/-- The sum of the coordinates. -/
def total (e : Fin k → ℝ) : ℝ := ∑ i, e i

/-- The life. -/
def life (m e : Fin k → ℝ) : ℝ := ∑ i, m i * e i

/-- The chance to have failed by the age `x`; 0 at ages up to 0. -/
noncomputable def failBy (m : Fin k → ℝ) (x : ℝ) : ℝ := if 0 < x then ∫ e in {e | life m e ≤ x}, exp (-total e) ∂standard k else 0

/-- The density at an age `x > 0`. `failBy_deriv` shows that it is the slope of `failBy`. -/
noncomputable def density (m : Fin k → ℝ) (x : ℝ) : ℝ := (∫ e in {e | life m e ≤ x}, (k - total e) * exp (-total e) ∂standard k) / x

lemma standard_eq : standard k = (volume : Measure (Fin k → ℝ)).restrict (univ.pi fun _ => Ioi 0) := by
  rw [standard, volume_pi, Measure.restrict_pi_pi]

lemma ae_pos : ∀ᵐ e ∂standard k, ∀ i, 0 < e i := by
  rw [standard_eq]
  filter_upwards [ae_restrict_mem (MeasurableSet.univ_pi fun _ => measurableSet_Ioi)] with e he i
  exact he i (mem_univ i)

@[fun_prop] lemma total_continuous : Continuous (total : (Fin k → ℝ) → ℝ) := by unfold total; fun_prop

@[fun_prop] lemma life_continuous (m : Fin k → ℝ) : Continuous (life m) := by unfold life; fun_prop

lemma measurable_by (m : Fin k → ℝ) (x : ℝ) : MeasurableSet {e | life m e ≤ x} := (isClosed_le (life_continuous m) continuous_const).measurableSet

/-! ## Integrals of `exp (- c total)` -/

lemma exp_total (c : ℝ) (e : Fin k → ℝ) : exp (-(c * total e)) = ∏ i, exp (-(c * e i)) := by
  rw [← exp_sum, total, Finset.mul_sum, Finset.sum_neg_distrib]

lemma one_integrable {c : ℝ} (hc : 0 < c) : Integrable (fun t : ℝ => exp (-(c * t))) (volume.restrict (Ioi 0)) := by
  have := integrableOn_exp_mul_Ioi (neg_neg_of_pos hc) 0
  simpa [IntegrableOn] using this

lemma exp_integrable {c : ℝ} (hc : 0 < c) : Integrable (fun e : Fin k → ℝ => exp (-(c * total e))) (standard k) := by
  simp only [exp_total]
  unfold standard
  exact Integrable.fintype_prod (f := fun _ : Fin k => fun t : ℝ => exp (-(c * t))) (μ := fun _ => volume.restrict (Ioi 0)) fun _ => one_integrable hc

lemma exp_integral {c : ℝ} (hc : 0 < c) : ∫ e : Fin k → ℝ, exp (-(c * total e)) ∂standard k = (1 / c) ^ k := by
  simp only [exp_total]
  rw [standard, integral_fintype_prod_eq_prod (fun _ : Fin k => fun t : ℝ => exp (-(c * t)))]
  have : ∫ t in Ioi (0:ℝ), exp (-(c * t)) = 1 / c := by
    have := integral_exp_mul_Ioi (neg_neg_of_pos hc) 0
    simpa using this
  simp [this]

/-- The chances add up to 1. -/
lemma standard_one : ∫ e : Fin k → ℝ, exp (-total e) ∂standard k = 1 := by simpa using exp_integral (k := k) one_pos

/-- `total * exp (- c total)`, by a slower exponential. -/
lemma total_le {c : ℝ} (hc : 0 < c) {t : ℝ} : t * exp (-(c * t)) ≤ 2 / c * exp (-(c / 2 * t)) := by
  have h1 := add_one_le_exp (c / 2 * t)
  have h2 : exp (-(c * t)) = exp (-(c / 2 * t)) * exp (-(c / 2 * t)) := by rw [← exp_add]; congr 1; ring
  have h3 : exp (c / 2 * t) * exp (-(c / 2 * t)) = 1 := by rw [← exp_add]; simp
  have h4 := exp_pos (-(c / 2 * t))
  rw [h2, ← mul_assoc]
  refine mul_le_mul_of_nonneg_right ?_ h4.le
  have h5 : c / 2 * t * exp (-(c / 2 * t)) ≤ 1 := by
    rw [← h3]; exact mul_le_mul_of_nonneg_right (by linarith) h4.le
  calc t * exp (-(c / 2 * t)) = 2 / c * (c / 2 * t * exp (-(c / 2 * t))) := by field_simp
    _ ≤ 2 / c * 1 := by gcongr
    _ = 2 / c := mul_one _

lemma total_nonneg : ∀ᵐ e ∂standard k, 0 ≤ total e := ae_pos.mono fun e h => Finset.sum_nonneg fun i _ => (h i).le

lemma total_integrable {c : ℝ} (hc : 0 < c) : Integrable (fun e : Fin k → ℝ => total e * exp (-(c * total e))) (standard k) := by
  refine ((exp_integrable (half_pos hc)).const_mul (2 / c)).mono' (by fun_prop : Continuous _).aestronglyMeasurable ?_
  filter_upwards [total_nonneg] with e he
  rw [norm_of_nonneg (by positivity)]; exact total_le hc

lemma weight_integrable : Integrable (fun e : Fin k → ℝ => (k - total e) * exp (-total e)) (standard k) := by
  have h1 := (exp_integrable (k := k) one_pos).const_mul (k:ℝ)
  have h2 := total_integrable (k := k) one_pos
  simp only [one_mul] at h1 h2
  exact (h1.sub h2).congr (ae_of_all _ fun _ => by simp only [Pi.sub_apply]; ring)

lemma plain_integrable : Integrable (fun e : Fin k → ℝ => exp (-total e)) (standard k) := by simpa using exp_integrable (k := k) one_pos

/-! ## The slope -/

/-- The chance to have failed by `s x`, with `s` in the integral. -/
lemma failBy_scale (m : Fin k → ℝ) {x s : ℝ} (hx : 0 < x) (hs : 0 < s) : failBy m (s * x) = s ^ k * ∫ e in {e | life m e ≤ x}, exp (-(s * total e)) ∂standard k := by
  rw [failBy, ite_eq_left (by positivity)]
  have e1 : ∀ (g : (Fin k → ℝ) → ℝ) (A : Set (Fin k → ℝ)), MeasurableSet A → ∫ e in A, g e ∂standard k = ∫ e in A ∩ univ.pi fun _ => Ioi 0, g e := fun g A hA => by
    rw [standard_eq, Measure.restrict_restrict hA]
  rw [e1 _ _ (measurable_by m _), e1 _ _ (measurable_by m _)]
  have h := Measure.setIntegral_comp_smul (volume : Measure (Fin k → ℝ)) (fun e => exp (-total e)) ({e | life m e ≤ x} ∩ univ.pi fun _ => Ioi 0) hs.ne'
  have e2 : s • ({e | life m e ≤ x} ∩ univ.pi fun _ => Ioi 0) = {e : Fin k → ℝ | life m e ≤ s * x} ∩ univ.pi fun _ => Ioi 0 := by
    ext e
    rw [mem_smul_set_iff_inv_smul_mem₀ hs.ne']
    have l : life m (s⁻¹ • e) = s⁻¹ * life m e := by simp only [life, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
    simp only [mem_inter_iff, mem_ofPred_eq, l, mem_univ_pi, mem_Ioi, Pi.smul_apply, smul_eq_mul, inv_mul_le_iff₀ hs, mul_pos_iff_of_pos_left (inv_pos.2 hs)]
  have e3 : ∀ e : Fin k → ℝ, total (s • e) = s * total e := fun e => by simp [total, Finset.mul_sum]
  rw [e2] at h
  simp only [e3, Module.finrank_fin_fun, smul_eq_mul] at h
  rw [h, abs_of_pos (by positivity), ← mul_assoc, mul_inv_cancel₀ (by positivity), one_mul]

/-- `density` is the slope of `failBy`. -/
theorem failBy_deriv (m : Fin k → ℝ) {x : ℝ} (hx : 0 < x) : HasDerivAt (failBy m) (density m x) x := by
  have hd := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := (standard k).restrict {e | life m e ≤ x}) (F := fun s e => exp (-(s * total e))) (F' := fun s e => -total e * exp (-(s * total e))) (x₀ := (1:ℝ)) (s := Ioi (1 / 2))
    (bound := fun e => total e * exp (-(1 / 2 * total e))) (Ioi_mem_nhds (by norm_num)) (Eventually.of_forall fun s => (by fun_prop : Continuous _).aestronglyMeasurable) (exp_integrable one_pos).restrict (by fun_prop : Continuous _).aestronglyMeasurable
    (ae_restrict_of_ae (total_nonneg.mono fun e he s hs => by
      have hs : 1 / 2 < s := hs
      rw [norm_mul, norm_neg, norm_of_nonneg he, norm_of_nonneg (exp_pos _).le]
      exact mul_le_mul_of_nonneg_left (exp_le_exp.2 (by nlinarith)) he))
    (total_integrable (by norm_num)).restrict
    (ae_of_all _ fun e s _ => by
      have := (((hasDerivAt_id s).mul_const (total e)).neg).exp
      exact this.congr_deriv (by simp only [id, Pi.neg_apply]; ring))
  have h1 := ((hasDerivAt_pow k (1:ℝ)).mul hd.2)
  have h2 : HasDerivAt (fun y : ℝ => y / x) (1 / x) x := (hasDerivAt_id x).div_const x
  have h3 := HasDerivAt.comp (h₂ := fun s : ℝ => s ^ k * ∫ e in {e | life m e ≤ x}, exp (-(s * total e)) ∂standard k) x (by rw [div_self hx.ne']; exact h1) h2
  refine (h3.congr_of_eventuallyEq ?_).congr_deriv ?_
  · filter_upwards [lt_mem_nhds hx] with y hy
    have := failBy_scale m hx (div_pos hy hx)
    rw [div_mul_cancel₀ _ hx.ne'] at this
    exact this
  · have a1 := (plain_integrable (k := k)).restrict (s := {e | life m e ≤ x})
    have a2 := (total_integrable (k := k) one_pos).restrict (s := {e | life m e ≤ x})
    simp only [one_mul] at a2
    simp only [one_pow, mul_one, one_mul, density, neg_mul]
    rw [integral_neg, ← integral_const_mul, ← sub_eq_add_neg, ← integral_sub (a1.const_mul _) a2, mul_one_div]
    congr 2; ext e; ring

/-! ## As the means move -/

/-- The integral of `g` where the life is at most `x`. -/
noncomputable def below (g : (Fin k → ℝ) → ℝ) (x : ℝ) (m : Fin k → ℝ) : ℝ := ∫ e in {e | life m e ≤ x}, g e ∂standard k

lemma level_null {m : Fin k → ℝ} (hm : m ≠ 0) (x : ℝ) : standard k {e | life m e = x} = 0 := by
  rw [standard_eq]
  refine (Measure.restrict_le_self (s := univ.pi fun _ => Ioi 0)).absolutelyContinuous ?_
  -- a level of a linear function that is not 0
  let φ : (Fin k → ℝ) →ₗ[ℝ] ℝ := ∑ i, m i • LinearMap.proj i
  have hφ : ∀ e, φ e = life m e := fun e => by simp [φ, life]
  rcases ({e | life m e = x}).eq_empty_or_nonempty with h | ⟨p, hp⟩
  · rw [h, measure_empty]
  have hs : {e | life m e = x} = (AffineSubspace.mk' p (LinearMap.ker φ) : Set (Fin k → ℝ)) := by
    ext e
    rw [SetLike.mem_coe, AffineSubspace.mem_mk', LinearMap.mem_ker, vsub_eq_sub, map_sub, hφ, hφ, sub_eq_zero]
    have hp : life m p = x := hp
    rw [hp]; rfl
  rw [hs]
  refine Measure.addHaar_affineSubspace _ _ fun h => hm ?_
  have h2 : LinearMap.ker φ = ⊤ := by rw [← AffineSubspace.direction_mk' p (LinearMap.ker φ), h, AffineSubspace.direction_top]
  ext i
  have h3 : φ (Pi.single i 1) = 0 := by rw [LinearMap.ker_eq_top.1 h2]; rfl
  simpa [φ, Pi.single_apply] using h3

variable {g : (Fin k → ℝ) → ℝ} {x : ℝ}

lemma life_continuous_mean (e : Fin k → ℝ) : Continuous fun m : Fin k → ℝ => life m e := by unfold life; fun_prop

lemma below_eq (g : (Fin k → ℝ) → ℝ) (x : ℝ) (m : Fin k → ℝ) : below g x m = ∫ e, {e | life m e ≤ x}.indicator g e ∂standard k := (integral_indicator (measurable_by m x)).symm

/-- Continuous in the means, 0 included. -/
theorem below_continuous (hg : Integrable g (standard k)) (hx : 0 < x) : Continuous (below g x) := by
  refine continuous_iff_continuousAt.2 fun m => ?_
  have e : below g x = fun m => ∫ e, {e | life m e ≤ x}.indicator g e ∂standard k := funext (below_eq g x)
  rw [ContinuousAt, e]
  have off : ∀ᵐ e ∂standard k, life m e ≠ x := by
    rcases eq_or_ne m 0 with rfl | hm
    · exact ae_of_all _ fun e => by simp [life, hx.ne]
    · exact measure_eq_zero_iff_ae_notMem.1 (level_null hm x)
  refine tendsto_integral_filter_of_dominated_convergence (fun e => ‖g e‖) (Eventually.of_forall fun m => hg.aestronglyMeasurable.indicator (measurable_by m x))
    (Eventually.of_forall fun m => ae_of_all _ fun e => norm_indicator_le_norm_self _ _) hg.norm ?_
  filter_upwards [off] with e he
  have hc := (life_continuous_mean e).tendsto m
  rcases lt_or_gt_of_ne he with h | h
  · refine tendsto_const_nhds.congr' ?_
    filter_upwards [hc.eventually (gt_mem_nhds h)] with m' h'
    rw [indicator_of_mem (show life m e ≤ x from h.le), indicator_of_mem (show life m' e ≤ x from h'.le)]
  · refine tendsto_const_nhds.congr' ?_
    filter_upwards [hc.eventually (lt_mem_nhds h)] with m' h'
    rw [indicator_of_notMem (show ¬life m e ≤ x from not_le.2 h), indicator_of_notMem (show ¬life m' e ≤ x from not_le.2 h')]

/-- The means that are not below 0. -/
def Means (k : ℕ) : Set (Fin k → ℝ) := {m | ∀ i, 0 ≤ m i}

/-- Far out some stage takes for ever. -/
theorem below_far (hg : Integrable g (standard k)) : Tendsto (below g x) (cocompact (Fin k → ℝ) ⊓ 𝓟 (Means k)) (𝓝 0) := by
  have e : below g x = fun m => ∫ e, {e | life m e ≤ x}.indicator g e ∂standard k := funext (below_eq g x)
  have z : (0:ℝ) = ∫ _e : Fin k → ℝ, (0:ℝ) ∂standard k := by simp
  rw [e, z]
  haveI : (cocompact (Fin k → ℝ)).IsCountablyGenerated := by rw [← Metric.cobounded_eq_cocompact, ← comap_norm_atTop]; infer_instance
  refine tendsto_integral_filter_of_dominated_convergence (fun e => ‖g e‖) (Eventually.of_forall fun m => hg.aestronglyMeasurable.indicator (measurable_by m x))
    (Eventually.of_forall fun m => ae_of_all _ fun e => norm_indicator_le_norm_self _ _) hg.norm ?_
  filter_upwards [ae_pos] with e he
  refine tendsto_const_nhds.congr' ?_
  -- the least `E i`
  obtain ⟨c, hc, hce⟩ : ∃ c, 0 < c ∧ ∀ i, c ≤ e i := by
    rcases isEmpty_or_nonempty (Fin k) with h | h
    · exact ⟨1, one_pos, fun i => (IsEmpty.false i).elim⟩
    · obtain ⟨i, hi⟩ := Finite.exists_min e
      exact ⟨e i, he i, hi⟩
  have far : ∀ᶠ m in cocompact (Fin k → ℝ), max x 0 / c < ‖m‖ := (tendsto_norm_cocompact_atTop.eventually_gt_atTop _)
  filter_upwards [far.filter_mono inf_le_left, (mem_inf_of_right (mem_principal_self _) : Means k ∈ cocompact (Fin k → ℝ) ⊓ 𝓟 (Means k))] with m h1 h2
  rw [indicator_of_notMem]
  intro h3
  have h3 : life m e ≤ x := h3
  have h4 : ‖m‖ ≤ max x 0 / c := by
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
    rw [norm_of_nonneg (h2 i), le_div_iff₀ hc]
    refine le_trans ?_ (le_max_left x 0)
    refine le_trans ?_ h3
    refine (mul_le_mul_of_nonneg_left (hce i) (h2 i)).trans ?_
    exact Finset.single_le_sum (f := fun i => m i * e i) (fun i _ => mul_nonneg (h2 i) (he i).le) (Finset.mem_univ i)
  linarith

/-! ## A stage that takes no time -/

lemma failBy_drop (i : Fin (k + 1)) (m : Fin k → ℝ) (x : ℝ) : failBy (i.insertNth 0 m : Fin (k + 1) → ℝ) x = failBy m x := by
  unfold failBy
  split_ifs with hx
  swap; · rfl
  have hp := measurePreserving_piFinSuccAbove (fun _ : Fin (k + 1) => (volume.restrict (Ioi (0:ℝ)))) i
  have e1 : ∀ e : Fin (k + 1) → ℝ, life (i.insertNth 0 m : Fin (k + 1) → ℝ) e = life m (i.removeNth e) := fun e => by
    unfold life; rw [Fin.sum_univ_succAbove _ i]; simp [Fin.removeNth]
  have e2 : ∀ e : Fin (k + 1) → ℝ, total e = e i + total (i.removeNth e) := fun e => by
    unfold total; rw [Fin.sum_univ_succAbove _ i]; simp [Fin.removeNth]
  rw [← integral_indicator (measurable_by _ x), ← integral_indicator (measurable_by _ x)]
  have h1 : ∫ e, {e | life (i.insertNth 0 m : Fin (k + 1) → ℝ) e ≤ x}.indicator (fun e => exp (-total e)) e ∂standard (k + 1) =
      ∫ q : ℝ × (Fin k → ℝ), exp (-q.1) * {e | life m e ≤ x}.indicator (fun e => exp (-total e)) q.2 ∂((volume.restrict (Ioi 0)).prod (standard k)) := by
    rw [standard, standard, ← hp.integral_comp' (g := fun q : ℝ × (Fin k → ℝ) => exp (-q.1) * {e | life m e ≤ x}.indicator (fun e => exp (-total e)) q.2)]
    refine integral_congr_ae (ae_of_all _ fun e => ?_)
    show _ = exp (-e i) * {e | life m e ≤ x}.indicator (fun e => exp (-total e)) (i.removeNth e)
    by_cases h : life m (i.removeNth e) ≤ x
    · rw [indicator_of_mem (show life _ e ≤ x by rw [e1]; exact h), indicator_of_mem (show life m _ ≤ x from h), ← exp_add, e2]; congr 1; ring
    · rw [indicator_of_notMem (show ¬life _ e ≤ x by rw [e1]; exact h), indicator_of_notMem (show ¬life m _ ≤ x from h), mul_zero]
  rw [h1, integral_prod_mul (fun t : ℝ => exp (-t))]
  have : ∫ t in Ioi (0:ℝ), exp (-t) = 1 := by simpa using integral_exp_neg_Ioi_zero
  rw [this, one_mul]

lemma density_drop (i : Fin (k + 1)) (m : Fin k → ℝ) (hx : 0 < x) : density (i.insertNth 0 m : Fin (k + 1) → ℝ) x = density m x := by
  have h1 := failBy_deriv (i.insertNth 0 m : Fin (k + 1) → ℝ) hx
  have e : failBy (i.insertNth 0 m : Fin (k + 1) → ℝ) = failBy m := funext (failBy_drop i m)
  rw [e] at h1
  exact h1.unique (failBy_deriv m hx)

end Surpyval.CountsStages

#print axioms Surpyval.CountsStages.failBy_deriv
#print axioms Surpyval.CountsStages.below_continuous
#print axioms Surpyval.CountsStages.below_far
#print axioms Surpyval.CountsStages.failBy_drop
