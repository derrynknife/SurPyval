import SurpyvalProofs.TwoLawsMeans

/-!
# When the error of the coefficients is normal in large samples

For Theorem 5 of `docs/proofs/regressions_by_moments_two_laws.rst`. An estimate whose error `d` fulfils
`E[u u'] d = mean of e u`, but for a part of the right side that goes to 0, where `e` is worked out from `T`
alone, has the mean 0 and the mean square `kappa`: then `√N` times the error of the coefficients goes in law to a normal
one with the variance matrix `kappa C⁻¹`. By the central limit theorem of Mathlib.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory Matrix
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.TwoLawsSample Surpyval.TwoLawsMeans

namespace Surpyval.TwoLawsNormal

variable {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] {Pr : Measure Ω} [IsProbabilityMeasure Pr]
  {P' : Measure Ω'} [IsProbabilityMeasure P'] {p : ℕ} {T : ℕ → Ω → ℝ} {Z : ℕ → Ω → Fin p → ℝ} {e : ℝ → ℝ}

/-- What goes in law to 0 goes to 0 in probability. -/
lemma in_probability {E : Type*} [NormedAddCommGroup E] [MeasurableSpace E] [BorelSpace E]
    {D : ℕ → Ω → E} {W : Ω' → E} (hW : ∀ ω, W ω = 0)
    (h : TendstoInDistribution D atTop W (fun _ => Pr) P') : TendstoInMeasure Pr D atTop 0 := by
  rw [tendstoInMeasure_iff_norm]
  intro ε hε
  set F : Set E := {x | ε ≤ ‖x‖} with hF
  have hFc : IsClosed F := isClosed_le continuous_const continuous_norm
  have h1 := ProbabilityMeasure.limsup_measure_closed_le_of_tendsto h.tendsto hFc
  have h2 : P'.map W F = 0 := by
    rw [Measure.map_apply_of_aemeasurable h.aemeasurable_limit hFc.measurableSet]
    have : W ⁻¹' F = ∅ := by
      ext ω; simp only [mem_preimage, hF, mem_ofPred_eq, hW, norm_zero, mem_empty_iff_false, iff_false]
      exact not_le.mpr hε
    rw [this, measure_empty]
  have h3 : ∀ N, Pr.map (D N) F = Pr {ω | ε ≤ ‖D N ω - (0 : Ω → E) ω‖} := fun N => by
    rw [Measure.map_apply_of_aemeasurable (h.forall_aemeasurable N) hFc.measurableSet]
    congr 1; ext ω; simp [hF]
  have h4 : limsup (fun N => Pr {ω | ε ≤ ‖D N ω - (0 : Ω → E) ω‖}) atTop ≤ 0 := by
    simp only [← h3]; rw [← h2]; exact h1
  exact tendsto_of_le_liminf_of_limsup_le (zero_le) h4

/-- the mean covariates -/
noncomputable def middle (Pr : Measure Ω) (Z : ℕ → Ω → Fin p → ℝ) (j : Fin p) : ℝ := ∫ ω, Z 0 ω j ∂Pr

/-- From the right side of the equations to the coefficients: `v ↦ C⁻¹ (v_j - z̄_j v_0)`. -/
noncomputable def pick (Pr : Measure Ω) (Z : ℕ → Ω → Fin p → ℝ) :
    (Fin (p + 1) → ℝ) →ₗ[ℝ] EuclideanSpace ℝ (Fin p) where
  toFun v := WithLp.toLp 2 ((spreadOf Pr Z)⁻¹ *ᵥ fun j => v j.succ - middle Pr Z j * v 0)
  map_add' v w := by
    rw [← WithLp.toLp_add, ← mulVec_add]
    congr 2; funext j; simp only [Pi.add_apply]; ring
  map_smul' c v := by
    rw [RingHom.id_apply, ← WithLp.toLp_smul, ← mulVec_smul]
    congr 2; funext j; simp only [Pi.smul_apply, smul_eq_mul]; ring

lemma pick_apply (v : Fin (p + 1) → ℝ) (i : Fin p) :
    (pick Pr Z v) i = ∑ j, (spreadOf Pr Z)⁻¹ i j * (v j.succ - middle Pr Z j * v 0) := rfl

section
variable (h : RandomSample Pr T Z)
include h

lemma pick_second (d : Fin (p + 1) → ℝ) :
    pick Pr Z (second Pr Z *ᵥ d) = WithLp.toLp 2 fun j => d j.succ := by
  have h00 : second Pr Z 0 0 = 1 := by simp [second, withOne]
  have h0 : ∀ j : Fin p, second Pr Z 0 j.succ = middle Pr Z j := fun j => by simp [second, withOne, middle]
  have h0' : ∀ j : Fin p, second Pr Z j.succ 0 = middle Pr Z j := fun j => by simp [second, withOne, middle]
  have hs : ∀ i j : Fin p, second Pr Z i.succ j.succ =
      spreadOf Pr Z i j + middle Pr Z i * middle Pr Z j := fun i j => by
    rw [spreadOf, covariance_eq_sub (Z_Lp h i) (Z_Lp h j)]
    simp [second, withOne, middle]
  have h1 : (fun j : Fin p => (second Pr Z *ᵥ d) j.succ - middle Pr Z j * (second Pr Z *ᵥ d) 0) =
      spreadOf Pr Z *ᵥ fun j => d j.succ := by
    funext i
    simp only [mulVec, dotProduct, Fin.sum_univ_succ, h00, h0, h0', hs]
    have : ∑ j : Fin p, (spreadOf Pr Z i j + middle Pr Z i * middle Pr Z j) * d j.succ =
        ∑ j, spreadOf Pr Z i j * d j.succ + middle Pr Z i * ∑ j, middle Pr Z j * d j.succ := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [this]; ring
  show WithLp.toLp 2 ((spreadOf Pr Z)⁻¹ *ᵥ _) = _
  rw [h1, mulVec_mulVec, nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).mp h.spread), one_mulVec]

/-- what the unit `k` adds to the right side -/
noncomputable def side (e : ℝ → ℝ) (y : (Fin p → ℝ) × ℝ) (i : Fin (p + 1)) : ℝ := e y.2 * withOne y.1 i

omit h [MeasurableSpace Ω] in
lemma side_meas (he : Measurable e) : Measurable (side (p := p) e) :=
  measurable_pi_iff.mpr fun i => (he.comp measurable_snd).mul ((measurable_one i).comp measurable_fst)

/-- `e` times something bounded of the covariates. -/
lemma noise_times (he : Measurable e) (h2 : MemLp (fun ω => e (T 0 ω)) 2 Pr) {g : (Fin p → ℝ) → ℝ}
    (hg : Measurable g) (hb : ∃ M : ℝ, ∀ᵐ ω ∂Pr, ‖g (Z 0 ω)‖ ≤ M) :
    MemLp (fun ω => e (T 0 ω) * g (Z 0 ω)) 2 Pr ∧
      ∫ ω, e (T 0 ω) * g (Z 0 ω) ∂Pr = (∫ ω, e (T 0 ω) ∂Pr) * ∫ ω, g (Z 0 ω) ∂Pr := by
  obtain ⟨M, hM⟩ := hb
  have hgm : AEStronglyMeasurable (fun ω => g (Z 0 ω)) Pr :=
    (hg.comp_aemeasurable (Z_meas h)).aestronglyMeasurable
  have hem : AEStronglyMeasurable (fun ω => e (T 0 ω)) Pr :=
    (he.comp_aemeasurable (T_meas h)).aestronglyMeasurable
  constructor
  · refine (memLp_two_iff_integrable_sq (hem.mul hgm)).mpr ?_
    have hi : Integrable (fun ω => e (T 0 ω) ^ 2 * g (Z 0 ω) ^ 2) Pr := by
      have hind : IndepFun (fun ω => e (T 0 ω) ^ 2) (fun ω => g (Z 0 ω) ^ 2) Pr :=
        h.apart.symm.comp (he.pow_const 2) (hg.pow_const 2)
      refine hind.integrable_mul ((memLp_two_iff_integrable_sq hem).mp h2)
        (Integrable.of_bound (hgm.pow 2) (M ^ 2) ?_)
      filter_upwards [hM] with ω hω
      rw [norm_pow]; gcongr
    simpa only [Pi.mul_apply, mul_pow] using hi
  · have hind : IndepFun (fun ω => e (T 0 ω)) (fun ω => g (Z 0 ω)) Pr := h.apart.symm.comp he hg
    exact hind.integral_fun_mul_eq_mul_integral hem hgm

lemma centred_bounded (j : Fin p) : ∃ M : ℝ, ∀ᵐ ω ∂Pr, ‖Z 0 ω j - middle Pr Z j‖ ≤ M := by
  obtain ⟨M, hM⟩ := h.bounded
  refine ⟨M + ‖middle Pr Z j‖, ?_⟩
  filter_upwards [hM] with ω hω
  exact (norm_sub_le _ _).trans (by gcongr; exact hω j)

variable {kappa : ℝ}

/-- The variance matrix of one unit's part of the coefficients is `kappa C⁻¹`. -/
lemma part_cov (he : Measurable e) (h2 : MemLp (fun ω => e (T 0 ω)) 2 Pr) (h0 : ∫ ω, e (T 0 ω) ∂Pr = 0)
    (hk : ∫ ω, e (T 0 ω) ^ 2 ∂Pr = kappa) (i j : Fin p) :
    cov[fun ω => pick Pr Z (side e (Z 0 ω, T 0 ω)) i, fun ω => pick Pr Z (side e (Z 0 ω, T 0 ω)) j; Pr] =
      (kappa • (spreadOf Pr Z)⁻¹) i j := by
  set C := spreadOf Pr Z with hC
  set m := middle Pr Z with hm
  have hform : ∀ i, (fun ω => pick Pr Z (side e (Z 0 ω, T 0 ω)) i) =
      fun ω => ∑ a, C⁻¹ i a * (e (T 0 ω) * (Z 0 ω a - m a)) := by
    intro i; funext ω
    rw [pick_apply]
    refine Finset.sum_congr rfl fun a _ => ?_
    simp only [side, withOne, Fin.cons_succ, Fin.cons_zero]; ring
  have hmeas : ∀ a : Fin p, Measurable fun z : Fin p → ℝ => z a - m a := fun a =>
    (measurable_pi_apply a).sub_const _
  have hL : ∀ a, MemLp (fun ω => e (T 0 ω) * (Z 0 ω a - m a)) 2 Pr := fun a =>
    (noise_times h he h2 (hmeas a) (centred_bounded h a)).1
  have hE : ∀ a, ∫ ω, e (T 0 ω) * (Z 0 ω a - m a) ∂Pr = 0 := fun a => by
    rw [(noise_times h he h2 (hmeas a) (centred_bounded h a)).2, h0, zero_mul]
  -- the variance matrix of `e (z - z̄)`
  have hcov : ∀ a b, cov[fun ω => e (T 0 ω) * (Z 0 ω a - m a), fun ω => e (T 0 ω) * (Z 0 ω b - m b); Pr] =
      kappa * C a b := by
    intro a b
    rw [covariance_eq_sub (hL a) (hL b), hE a, zero_mul, sub_zero]
    have h3 : (fun ω => e (T 0 ω) * (Z 0 ω a - m a)) * (fun ω => e (T 0 ω) * (Z 0 ω b - m b)) =
        fun ω => e (T 0 ω) ^ 2 * ((Z 0 ω a - m a) * (Z 0 ω b - m b)) := by
      funext ω; simp only [Pi.mul_apply]; ring
    rw [h3]
    have hind : IndepFun (fun ω => e (T 0 ω) ^ 2)
        (fun ω => (Z 0 ω a - m a) * (Z 0 ω b - m b)) Pr :=
      h.apart.symm.comp (he.pow_const 2) ((hmeas a).mul (hmeas b))
    rw [hind.integral_fun_mul_eq_mul_integral
      ((he.pow_const 2).comp_aemeasurable (T_meas h)).aestronglyMeasurable
      (((hmeas a).mul (hmeas b)).comp_aemeasurable (Z_meas h)).aestronglyMeasurable, hk]
    rfl
  rw [hform i, hform j, covariance_fun_sum_fun_sum (fun a => (hL a).const_mul _) fun b => (hL b).const_mul _]
  have h5 : ∀ a b, cov[fun ω => C⁻¹ i a * (e (T 0 ω) * (Z 0 ω a - m a)),
      fun ω => C⁻¹ j b * (e (T 0 ω) * (Z 0 ω b - m b)); Pr] = C⁻¹ i a * (C⁻¹ j b * (kappa * C a b)) :=
    fun a b => by rw [covariance_const_mul_left, covariance_const_mul_right, hcov]
  rw [Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => h5 a b]
  have hsymm : C⁻¹ᵀ = C⁻¹ := by
    have := (spread_posDef h).inv.isHermitian
    rwa [IsHermitian, conjTranspose_eq_transpose_of_trivial] at this
  have h4 : ∑ a, ∑ b, C⁻¹ i a * (C⁻¹ j b * (kappa * C a b)) = kappa * (C⁻¹ * C * C⁻¹ᵀ) i j := by
    rw [Matrix.mul_apply, Finset.mul_sum, Finset.sum_comm]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [Matrix.mul_apply, Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun a _ => by rw [transpose_apply]; ring
  rw [h4, nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).mp h.spread), one_mul, hsymm]
  rfl

/-- the parts of the right side, and one more number worked out from `T` -/
noncomputable def wide (e f : ℝ → ℝ) (y : (Fin p → ℝ) × ℝ) (o : Option (Fin (p + 1))) : ℝ :=
  o.elim (f y.2) (side e y)

/-- **The large-sample law of an estimate of the coefficients.** `d N` is its error in `(θ0, γ)`. What is left
over may be a share of the right side, or of the mean of another number `f(T)` with the mean 0. -/
theorem error_goes_normal_with (he : Measurable e) (h2 : MemLp (fun ω => e (T 0 ω)) 2 Pr)
    (h0 : ∫ ω, e (T 0 ω) ∂Pr = 0) (hk : ∫ ω, e (T 0 ω) ^ 2 ∂Pr = kappa)
    {f : ℝ → ℝ} (hf : Measurable f) (hf2 : MemLp (fun ω => f (T 0 ω)) 2 Pr) (hf0 : ∫ ω, f (T 0 ω) ∂Pr = 0)
    {d : ℕ → Ω → Fin (p + 1) → ℝ} (hd : ∀ N, AEMeasurable (d N) Pr)
    (hlin : ∀ᵐ ω ∂Pr, ∃ s : ℕ → ℝ, Tendsto s atTop (𝓝 0) ∧ ∀ᶠ N in atTop, ∀ i,
      |(second Pr Z *ᵥ d N ω) i - meanOf (fun k => side e (Z k ω, T k ω) i) N| ≤
        s N * (∑ j, |meanOf (fun k => side e (Z k ω, T k ω) j) N| + |meanOf (fun k => f (T k ω)) N|))
    {Y : Ω' → EuclideanSpace ℝ (Fin p)}
    (hY : HasLaw Y (multivariateGaussian 0 (kappa • (spreadOf Pr Z)⁻¹)) P') :
    TendstoInDistribution (fun (N : ℕ) ω => √N • WithLp.toLp 2 fun j => d N ω (Fin.succ j)) atTop Y
      (fun _ => Pr) P' := by
  set L := pick Pr Z with hL
  have hLc : Continuous L := L.continuous_of_finiteDimensional
  -- the two sums to which the central limit theorem is applied
  let X : ℕ → Ω → EuclideanSpace ℝ (Fin p) := fun k ω => L (side e (Z k ω, T k ω))
  let V : ℕ → Ω → EuclideanSpace ℝ (Option (Fin (p + 1))) := fun k ω => WithLp.toLp 2 (wide e f (Z k ω, T k ω))
  have mX : Measurable fun y : (Fin p → ℝ) × ℝ => L (side e y) := hLc.measurable.comp (side_meas he)
  have mV : Measurable fun y : (Fin p → ℝ) × ℝ =>
      (WithLp.toLp 2 (wide e f y) : EuclideanSpace ℝ (Option (Fin (p + 1)))) := by
    refine (PiLp.continuous_toLp 2 _).measurable.comp (measurable_pi_iff.mpr fun o => ?_)
    cases o with
    | none => exact hf.comp measurable_snd
    | some i => exact measurable_pi_iff.mp (side_meas he) i
  have hb := one_bounded h
  have side2 : ∀ i, MemLp (fun ω => side e (Z 0 ω, T 0 ω) i) 2 Pr ∧
      ∫ ω, side e (Z 0 ω, T 0 ω) i ∂Pr = 0 := by
    intro i
    obtain ⟨M, hM⟩ := hb
    obtain ⟨a, b⟩ := noise_times h he h2 (measurable_one i) ⟨M, hM.mono fun ω hω => hω i⟩
    exact ⟨a, by rw [show (fun ω => side e (Z 0 ω, T 0 ω) i) = fun ω => e (T 0 ω) * withOne (Z 0 ω) i from rfl,
      b, h0, zero_mul]⟩
  have X2 : MemLp (X 0) 2 Pr := by
    refine MemLp.of_eval_piLp fun i => ?_
    have : (fun ω => X 0 ω i) = fun ω => ∑ j, (spreadOf Pr Z)⁻¹ i j *
        (side e (Z 0 ω, T 0 ω) j.succ - middle Pr Z j * side e (Z 0 ω, T 0 ω) 0) := rfl
    rw [this]
    exact memLp_finsetSum _ fun j _ => ((side2 j.succ).1.sub ((side2 0).1.const_mul _)).const_mul _
  have V2 : MemLp (V 0) 2 Pr := MemLp.of_eval_piLp fun o => by
    cases o with
    | none => exact hf2
    | some i => exact (side2 i).1
  have X0 : Pr[X 0] = 0 := by
    ext i
    rw [eval_integral_piLp fun i => (X2.eval_piLp i).integrable (by norm_num)]
    have : (fun ω => X 0 ω i) = fun ω => ∑ j, (spreadOf Pr Z)⁻¹ i j *
        (side e (Z 0 ω, T 0 ω) j.succ - middle Pr Z j * side e (Z 0 ω, T 0 ω) 0) := rfl
    have I : ∀ j, Integrable (fun ω => side e (Z 0 ω, T 0 ω) j) Pr := fun j =>
      (side2 j).1.integrable (by norm_num)
    rw [this, integral_finsetSum _ fun j _ => ((I j.succ).sub ((I 0).const_mul _)).const_mul _]
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [integral_const_mul, integral_sub (I j.succ) ((I 0).const_mul _), integral_const_mul,
      (side2 j.succ).2, (side2 0).2]
    simp
  have V0 : Pr[V 0] = 0 := by
    ext i
    rw [eval_integral_piLp fun i => (V2.eval_piLp i).integrable (by norm_num)]
    cases i with
    | none => exact hf0
    | some i => exact (side2 i).2
  have cltX : TendstoInDistribution (fun (N : ℕ) ω => (√N)⁻¹ • ∑ k ∈ Finset.range N, X k ω) atTop Y
      (fun _ => Pr) P' :=
    tendstoInDistribution_inv_sqrt_smul_sum hY X0 (part_cov h he h2 h0 hk) X2
      (h.units.comp (fun _ y => L (side e y)) fun _ => mX) fun k => (h.alike k).comp mX
  let SV : Matrix (Option (Fin (p + 1))) (Option (Fin (p + 1))) ℝ := fun i j => cov[fun ω => V 0 ω i, fun ω => V 0 ω j; Pr]
  have cltV : TendstoInDistribution (fun (N : ℕ) ω => (√N)⁻¹ • ∑ k ∈ Finset.range N, V k ω) atTop
      (id : EuclideanSpace ℝ (Option (Fin (p + 1))) → _) (fun _ => Pr) (multivariateGaussian 0 SV) :=
    tendstoInDistribution_inv_sqrt_smul_sum ⟨aemeasurable_id, Measure.map_id⟩ V0 (fun _ _ => rfl) V2
      (h.units.comp (fun _ y => WithLp.toLp 2 (wide e f y)) fun _ => mV) fun k => (h.alike k).comp mV
  -- what is left
  set A : ℕ → Ω → EuclideanSpace ℝ (Fin p) := fun N ω => √N • WithLp.toLp 2 fun j => d N ω (Fin.succ j) with hA
  set B : ℕ → Ω → EuclideanSpace ℝ (Fin p) := fun N ω => (√N)⁻¹ • ∑ k ∈ Finset.range N, X k ω with hB
  set G : ℕ → Ω → EuclideanSpace ℝ (Option (Fin (p + 1))) := fun N ω => (√N)⁻¹ • ∑ k ∈ Finset.range N, V k ω with hG
  have mA : ∀ N, AEMeasurable (A N) Pr := fun N => by
    have h3 : Measurable fun v : Fin (p + 1) → ℝ =>
        √(N : ℝ) • (WithLp.toLp 2 fun j : Fin p => v j.succ : EuclideanSpace ℝ (Fin p)) := by
      have : Continuous fun v : Fin (p + 1) → ℝ =>
          √(N : ℝ) • (WithLp.toLp 2 fun j : Fin p => v j.succ : EuclideanSpace ℝ (Fin p)) := by fun_prop
      exact this.measurable
    exact h3.comp_aemeasurable (hd N)
  have mB := cltX.forall_aemeasurable
  have mG := cltV.forall_aemeasurable
  obtain ⟨c, hc⟩ : ∃ c : ℝ, ∀ v, ‖L v‖ ≤ c * ‖v‖ :=
    ⟨‖L.toContinuousLinearMap‖, fun v => L.toContinuousLinearMap.le_opNorm v⟩
  have hsqrt : ∀ N : ℕ, √(N : ℝ) * ((N : ℝ)⁻¹) = (√N)⁻¹ := fun N => by
    rcases Nat.eq_zero_or_pos N with rfl | hN
    · simp
    · have : (0 : ℝ) < N := Nat.cast_pos.mpr hN
      have h3 : √(N : ℝ) * √N = N := mul_self_sqrt this.le
      field_simp; rw [sq]; exact h3
  -- the difference, by the part of the equations that is left over
  have hdiff : ∀ N ω, A N ω - B N ω = √N • L (second Pr Z *ᵥ d N ω -
      fun i => meanOf (fun k => side e (Z k ω, T k ω) i) N) := by
    intro N ω
    have h3 : (fun i => meanOf (fun k => side e (Z k ω, T k ω) i) N) =
        ((N : ℝ)⁻¹) • ∑ k ∈ Finset.range N, side e (Z k ω, T k ω) := by
      funext i; simp [meanOf, div_eq_inv_mul, Finset.sum_apply]
    rw [map_sub, pick_second h, h3, map_smul, map_sum, smul_sub, smul_smul, hsqrt]
  have hGabs : ∀ (N : ℕ) ω, √N * (∑ j, |meanOf (fun k => side e (Z k ω, T k ω) j) N| +
      |meanOf (fun k => f (T k ω)) N|) ≤ (p + 2) * ‖G N ω‖ := by
    intro N ω
    have h3 : ∀ o, √N * |meanOf (fun k => wide e f (Z k ω, T k ω) o) N| = |G N ω o| := by
      intro o
      have : G N ω o = √N * meanOf (fun k => wide e f (Z k ω, T k ω) o) N := by
        rw [hG, meanOf, div_eq_mul_inv, mul_comm (∑ k ∈ _, _), ← mul_assoc, hsqrt]
        simp [V, Finset.sum_apply]
      rw [this, abs_mul, abs_of_nonneg (sqrt_nonneg _)]
    have h4 : ∑ j, |meanOf (fun k => side e (Z k ω, T k ω) j) N| + |meanOf (fun k => f (T k ω)) N| =
        ∑ o, |meanOf (fun k => wide e f (Z k ω, T k ω) o) N| := by
      rw [Fintype.sum_option, add_comm]; rfl
    rw [h4, Finset.mul_sum, Finset.sum_congr rfl fun j _ => h3 j]
    calc ∑ o, |G N ω o| ≤ ∑ _o : Option (Fin (p + 1)), ‖G N ω‖ :=
          Finset.sum_le_sum fun j _ => PiLp.norm_apply_le (G N ω) j
      _ = _ := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_option, Fintype.card_fin, nsmul_eq_mul]
        push_cast; ring
  -- over `1 + ‖G‖` it goes to 0 with probability 1
  let q : ℕ → Ω → EuclideanSpace ℝ (Fin p) := fun N ω => (1 + ‖G N ω‖)⁻¹ • (A N ω - B N ω)
  have mq : ∀ N, AEMeasurable (q N) Pr := fun N =>
    ((mG N).norm.const_add 1).inv.smul ((mA N).sub (mB N))
  have hq : ∀ᵐ ω ∂Pr, Tendsto (fun N => q N ω) atTop (𝓝 0) := by
    filter_upwards [hlin] with ω ⟨s, hs, hev⟩
    have hb0 : Tendsto (fun N => c * (|s N| * (p + 2))) atTop (𝓝 0) := by
      simpa using ((hs.abs.mul_const ((p : ℝ) + 2)).const_mul c)
    refine squeeze_zero_norm' ?_ hb0
    filter_upwards [hev] with N hN
    have hc0 : 0 ≤ c := by
      have := (norm_nonneg _).trans (hc (Pi.single 0 1))
      have h4 : (0 : ℝ) < ‖(Pi.single 0 1 : Fin (p + 1) → ℝ)‖ := norm_pos_iff.mpr (by simp)
      exact nonneg_of_mul_nonneg_left this h4
    set S := ∑ j, |meanOf (fun k => side e (Z k ω, T k ω) j) N| + |meanOf (fun k => f (T k ω)) N|
    have hS : 0 ≤ S := add_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _) (abs_nonneg _)
    have h5 : ‖second Pr Z *ᵥ d N ω - fun i => meanOf (fun k => side e (Z k ω, T k ω) i) N‖ ≤ |s N| * S := by
      refine (pi_norm_le_iff_of_nonneg (by positivity)).mpr fun i => ?_
      exact (hN i).trans (by gcongr; exact le_abs_self _)
    have h6 : ‖A N ω - B N ω‖ ≤ c * (|s N| * (p + 2)) * ‖G N ω‖ := by
      rw [hdiff, norm_smul, norm_of_nonneg (sqrt_nonneg _)]
      calc √N * ‖L (second Pr Z *ᵥ d N ω - fun i => meanOf (fun k => side e (Z k ω, T k ω) i) N)‖
          ≤ √N * (c * (|s N| * S)) := by gcongr; exact (hc _).trans (by gcongr)
        _ = c * |s N| * (√N * S) := by ring
        _ ≤ c * |s N| * ((p + 2) * ‖G N ω‖) := mul_le_mul_of_nonneg_left (hGabs N ω) (by positivity)
        _ = _ := by ring
    rw [norm_smul, norm_inv, norm_of_nonneg (by positivity : 0 ≤ 1 + ‖G N ω‖), inv_mul_le_iff₀ (by positivity)]
    refine h6.trans ?_
    rw [mul_comm (1 + ‖G N ω‖)]
    gcongr
    linarith
  have hqm : TendstoInMeasure Pr q atTop fun _ => 0 :=
    tendstoInMeasure_of_tendsto_ae (fun N => (mq N).aestronglyMeasurable) hq
  -- and so in probability
  have hdist : TendstoInDistribution (fun N ω => (1 + ‖G N ω‖) • q N ω) atTop
      (fun x : EuclideanSpace ℝ (Option (Fin (p + 1))) => (1 + ‖id x‖) • (0 : EuclideanSpace ℝ (Fin p)))
      (fun _ => Pr) (multivariateGaussian 0 SV) :=
    cltV.continuous_comp_prodMk_of_tendstoInMeasure_const
      (g := fun y : EuclideanSpace ℝ (Option (Fin (p + 1))) × EuclideanSpace ℝ (Fin p) => (1 + ‖y.1‖) • y.2)
      (by fun_prop) hqm mq
  have hback : (fun N ω => (1 + ‖G N ω‖) • q N ω) = A - B := by
    funext N ω
    simp only [q, smul_smul, Pi.sub_apply]
    rw [mul_inv_cancel₀ (by positivity), one_smul]
  rw [hback] at hdist
  exact tendstoInDistribution_of_tendstoInMeasure_sub (X := B) A Y cltX
    (in_probability (fun _ => smul_zero _) hdist) mA

/-- The same without a second number. -/
theorem error_goes_normal (he : Measurable e) (h2 : MemLp (fun ω => e (T 0 ω)) 2 Pr)
    (h0 : ∫ ω, e (T 0 ω) ∂Pr = 0) (hk : ∫ ω, e (T 0 ω) ^ 2 ∂Pr = kappa)
    {d : ℕ → Ω → Fin (p + 1) → ℝ} (hd : ∀ N, AEMeasurable (d N) Pr)
    (hlin : ∀ᵐ ω ∂Pr, ∃ s : ℕ → ℝ, Tendsto s atTop (𝓝 0) ∧ ∀ᶠ N in atTop, ∀ i,
      |(second Pr Z *ᵥ d N ω) i - meanOf (fun k => side e (Z k ω, T k ω) i) N| ≤
        s N * ∑ j, |meanOf (fun k => side e (Z k ω, T k ω) j) N|)
    {Y : Ω' → EuclideanSpace ℝ (Fin p)}
    (hY : HasLaw Y (multivariateGaussian 0 (kappa • (spreadOf Pr Z)⁻¹)) P') :
    TendstoInDistribution (fun (N : ℕ) ω => √N • WithLp.toLp 2 fun j => d N ω (Fin.succ j)) atTop Y
      (fun _ => Pr) P' :=
  error_goes_normal_with h he h2 h0 hk (f := fun _ => 0) measurable_const (memLp_const 0) (by simp) hd
    (by simpa [meanOf] using hlin) hY

end

end Surpyval.TwoLawsNormal

#print axioms Surpyval.TwoLawsNormal.error_goes_normal
