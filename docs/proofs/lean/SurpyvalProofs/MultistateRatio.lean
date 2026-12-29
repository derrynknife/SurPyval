import SurpyvalProofs.MultistateLawsStretch
import SurpyvalProofs.GeneralLeindler
import SurpyvalProofs.GeneralBest
import SurpyvalProofs.FirstPageLooked

/-!
# Causes with a law each, and windows: with the ratio of the slopes held, or in a range

Theorems 21 and 22 of `docs/proofs/multistate.rst`. The parameters are the points `θ` of any space `E`; the place `a i k θ` of the cause `k` for the row `i`, and
its slope `b k θ`, are linear in them (but for a number), so that covariates that act on `z` are taken in. All causes are on one axis `y`: the age, or its log.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateRatio

open FirstPageLaw FirstPageFamilies FirstPageLooked MultistateLaws

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-! ## The integral of a window -/

/-- The log of the survival is concave. -/
lemma logS_concave (L : Law) : ConcaveOn ℝ univ fun z => log (1 - L.F z) := by
  refine AntitoneOn.concaveOn_of_deriv convex_univ (fun z _ => (hasDeriv_logS L z).continuousAt.continuousWithinAt)
    (fun z _ => (hasDeriv_logS L z).differentiableAt.differentiableWithinAt) fun x _ y _ hxy => ?_
  rw [(hasDeriv_logS L x).deriv, (hasDeriv_logS L y).deriv]
  exact (falls_logS L).antitone hxy

lemma S_mean (L : Law) {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (hpq : p + q = 1) (x y : ℝ) :
    (1 - L.F x) ^ p * (1 - L.F y) ^ q ≤ 1 - L.F (p * x + q * y) := by
  have h := (logS_concave L).2 (mem_univ x) (mem_univ y) hp.le hq.le hpq
  simp only [smul_eq_mul] at h
  have hx := sub_pos.mpr (L.F_lt_one x)
  have hy := sub_pos.mpr (L.F_lt_one y)
  rw [rpow_def_of_pos hx, rpow_def_of_pos hy, ← exp_add, ← le_log_iff_exp_le (sub_pos.mpr (L.F_lt_one _))]
  linarith

lemma φ_mean (L : Law) {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (hpq : p + q = 1) (x y : ℝ) : L.φ x ^ p * L.φ y ^ q ≤ L.φ (p * x + q * y) := by
  have h := L.strictConcave_h.concaveOn.2 (mem_univ x) (mem_univ y) hp.le hq.le hpq
  simp only [smul_eq_mul] at h
  unfold Law.φ
  rw [← exp_mul, ← exp_mul, ← exp_add]
  exact exp_le_exp.mpr (by linarith)

lemma φ_integrable (L : Law) : Integrable L.φ := by
  have h : ∀ x : ℝ, start .age < (x : EReal) := EReal.bot_lt_coe
  refine (scale_life (c := .age) (L := L) (a := 0) one_pos).int.congr (ae_of_all _ fun x => ?_)
  rw [scaleDens_eq (h x)]; simp [Clock.at, pace]

lemma φ_measurable (L : Law) : Measurable L.φ := L.continuous_φ.measurable

/-- The ends of a window on the line of the law: linear in the parameters. -/
def Between (U : Set ℝ) (A B : E →ᵃ[ℝ] ℝ) (θ : E) : Set ℝ := {z | (z - A θ) / B θ ∈ U}

/-- **What Theorems 21 and 22 rest on** (a theorem of Prékopa's). The density of one law times the survivals of others, at places that are linear in the
parameters and in `z` together, integrated between ends that are linear in the parameters: its log is concave. -/
lemma window_concave {J : Type*} (s : Finset J) (L₀ : Law) (L : J → Law) (A B : E →ᵃ[ℝ] ℝ) (α : J → E →ᵃ[ℝ] ℝ) (r : J → ℝ) {U : Set ℝ}
    (hU : U.OrdConnected) (hU0 : 0 < volume U) :
    ConcaveOn ℝ {θ | 0 < B θ} fun θ => log (∫ z in Between U A B θ, L₀.φ z * ∏ j ∈ s, (1 - (L j).F (α j θ + r j * z))) := by
  classical
  have hUm : MeasurableSet U := hU.measurableSet
  have hS : Convex ℝ {θ : E | 0 < B θ} := (convex_Ioi (0 : ℝ)).affine_preimage B
  have hBm : ∀ θ, MeasurableSet (Between U A B θ) := fun θ => (by fun_prop : Measurable fun z : ℝ => (z - A θ) / B θ) hUm
  set ψ : E → ℝ → ℝ := fun θ z => L₀.φ z * ∏ j ∈ s, (1 - (L j).F (α j θ + r j * z))
  have hψ : ∀ θ z, 0 < ψ θ z := fun θ z => mul_pos (L₀.φ_pos z) (Finset.prod_pos fun j _ => sub_pos.mpr ((L j).F_lt_one _))
  have hψc : ∀ θ, Continuous (ψ θ) := fun θ => L₀.continuous_φ.mul (continuous_finsetProd _ fun j _ =>
    continuous_const.sub ((L j).continuous_F.comp (by fun_prop)))
  have hψi : ∀ θ, Integrable (ψ θ) := fun θ => by
    refine (φ_integrable L₀).mono' (hψc θ).aestronglyMeasurable (ae_of_all _ fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_pos (hψ θ z)]
    exact mul_le_of_le_one_right (L₀.φ_pos z).le (Finset.prod_le_one₀ (fun j _ => (sub_pos.mpr ((L j).F_lt_one _)).le)
      fun j _ => by linarith [(L j).F_pos (α j θ + r j * z)])
  set φ : E → (Fin 1 → ℝ) → ℝ := fun θ x => (Between U A B θ).indicator (ψ θ) (x 0)
  have hint : ∀ θ, ∫ x, φ θ x = ∫ z in Between U A B θ, ψ θ z := fun θ => by
    rw [← integral_indicator (hBm θ)]
    exact (volume_preserving_funUnique (Fin 1) ℝ).integral_comp' (g := (Between U A B θ).indicator (ψ θ))
  -- a window is not empty
  have hvol : ∀ θ, 0 < B θ → 0 < volume (Between U A B θ) := fun θ hB => by
    have e : Between U A B θ = (fun u => B θ * u + A θ) '' U := by
      ext z; constructor
      · intro hz; exact ⟨_, hz, by field_simp; ring⟩
      · rintro ⟨u, hu, rfl⟩
        show (B θ * u + A θ - A θ) / B θ ∈ U
        rwa [add_sub_cancel_right, mul_div_cancel_left₀ _ hB.ne']
    have h1 := GeneralLeindler.volume_affine ⟨B θ, hB.le⟩ (A θ) U
    rw [e]
    refine lt_of_lt_of_eq (ENNReal.mul_pos ?_ hU0.ne') h1.symm
    exact ENNReal.coe_ne_zero.mpr fun h => hB.ne' (congrArg NNReal.toReal h)
  have key := GeneralLeindler.integral_logConcave (S := {θ : E | 0 < B θ}) hS (n := 1) (φ := φ)
    (fun θ x => indicator_nonneg (fun z _ => (hψ θ z).le) _)
    (fun θ _ => ((hψc θ).measurable.indicator (hBm θ)).comp (measurable_pi_apply 0))
    (fun θ _ => ((volume_preserving_funUnique (Fin 1) ℝ).integrable_comp_emb (MeasurableEquiv.measurableEmbedding _)).mpr ((hψi θ).indicator (hBm θ)))
    (fun θ hθ => by
      rw [hint, setIntegral_pos_iff_support_of_nonneg_ae (ae_of_all _ fun z => (hψ θ z).le) (hψi θ).integrableOn]
      refine lt_of_lt_of_le (hvol θ hθ) (measure_mono fun z hz => ⟨(hψ θ z).ne', hz⟩))
    fun θ hθ θ' hθ' p q hp hq hpq x y => by
      have hθ : 0 < B θ := hθ
      have hθ' : 0 < B θ' := hθ'
      simp only [φ, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      by_cases hx : x 0 ∈ Between U A B θ
      swap
      · rw [indicator_of_notMem hx, zero_rpow hp.ne', zero_mul]
        exact indicator_nonneg (fun z _ => (hψ _ z).le) _
      by_cases hy : y 0 ∈ Between U A B θ'
      swap
      · rw [indicator_of_notMem hy, zero_rpow hq.ne', mul_zero]
        exact indicator_nonneg (fun z _ => (hψ _ z).le) _
      have aff : ∀ f : E →ᵃ[ℝ] ℝ, f (p • θ + q • θ') = p * f θ + q * f θ' := fun f => by
        have := Convex.combo_affine_apply (f := f) (x := θ) (y := θ') hpq
        simpa using this
      have hB : 0 < p * B θ + q * B θ' := by positivity
      -- the point between is in the window between
      have hz : p * x 0 + q * y 0 ∈ Between U A B (p • θ + q • θ') := by
        show (p * x 0 + q * y 0 - A (p • θ + q • θ')) / B (p • θ + q • θ') ∈ U
        rw [aff, aff]
        set u := (x 0 - A θ) / B θ
        set v := (y 0 - A θ') / B θ'
        have hu : x 0 = B θ * u + A θ := by simp only [u]; field_simp; ring
        have hv : y 0 = B θ' * v + A θ' := by simp only [v]; field_simp; ring
        have e : (p * x 0 + q * y 0 - (p * A θ + q * A θ')) / (p * B θ + q * B θ') = (p * B θ * u + q * B θ' * v) / (p * B θ + q * B θ') := by
          rw [hu, hv]; congr 1; ring
        rw [e]
        have h1 : 0 < p * B θ := by positivity
        have h2 : 0 < q * B θ' := by positivity
        rcases le_total u v with h | h
        · refine hU.out hx hy ⟨?_, ?_⟩
          · rw [le_div_iff₀ hB]; nlinarith
          · rw [div_le_iff₀ hB]; nlinarith
        · refine hU.out hy hx ⟨?_, ?_⟩
          · rw [le_div_iff₀ hB]; nlinarith
          · rw [div_le_iff₀ hB]; nlinarith
      rw [indicator_of_mem hx, indicator_of_mem hy, indicator_of_mem hz]
      have hS0 : ∀ j t, 0 ≤ 1 - (L j).F t := fun j t => (sub_pos.mpr ((L j).F_lt_one t)).le
      simp only [ψ]
      rw [mul_rpow (L₀.φ_pos _).le (Finset.prod_nonneg fun j _ => hS0 j _), mul_rpow (L₀.φ_pos _).le (Finset.prod_nonneg fun j _ => hS0 j _),
        ← Real.finsetProd_rpow _ _ fun j _ => hS0 j _, ← Real.finsetProd_rpow _ _ fun j _ => hS0 j _, mul_mul_mul_comm, ← Finset.prod_mul_distrib]
      refine mul_le_mul (φ_mean L₀ hp hq hpq _ _) (Finset.prod_le_prod₀ (fun j _ => mul_nonneg (rpow_nonneg (hS0 j _) _) (rpow_nonneg (hS0 j _) _))
        fun j _ => ?_) (Finset.prod_nonneg fun j _ => mul_nonneg (rpow_nonneg (hS0 j _) _) (rpow_nonneg (hS0 j _) _)) (L₀.φ_pos _).le
      refine (S_mean (L j) hp hq hpq _ _).trans (le_of_eq ?_)
      rw [aff]; congr 2; ring
  exact key.congr fun θ _ => by simp only [hint]; rfl

/-! ## From the ages to the line of the law -/

/-- The window on the axis `y`. -/
def winY (c : Clock) (l r : EReal) : Set ℝ := {u | back c u ∈ win l r}

lemma winY_ord (c : Clock) (l r : EReal) : (winY c l r).OrdConnected := by
  refine ⟨fun x hx y hy z hz => ⟨?_, ?_⟩⟩
  · exact hx.1.trans_le (EReal.coe_le_coe_iff.mpr ((back_mono c).monotone hz.1))
  · exact (EReal.coe_le_coe_iff.mpr ((back_mono c).monotone hz.2)).trans hy.2

lemma winY_pos {c : Clock} {l r : EReal} (hlr : l < r) (hr : start c < r) : 0 < volume (winY c l r) := by
  obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (max_lt hlr hr)
  obtain ⟨y, h3, h4⟩ := EReal.lt_iff_exists_real_btwn.mp h2
  have hx : start c < (x : EReal) := lt_of_le_of_lt (le_max_right _ _) h1
  refine lt_of_lt_of_le (b := volume (Ioc (c.at x) (c.at y))) ?_ (measure_mono fun u hu => ⟨?_, ?_⟩)
  · simpa using at_strict hx (EReal.coe_lt_coe_iff.mp h3)
  · refine (lt_of_le_of_lt (le_max_left _ _) h1).trans (EReal.coe_lt_coe_iff.mpr ?_)
    conv_lhs => rw [← back_at hx]
    exact back_mono c hu.1
  · refine (EReal.coe_le_coe_iff.mpr ?_).trans h4.le
    conv_rhs => rw [← back_at (hx.trans h3)]
    exact (back_mono c).monotone hu.2

/-- The integral over the ages of a window, on the line of the law. -/
lemma window_line {c : Clock} (L : Law) {a b : ℝ} (hb : 0 < b) (l r : EReal) (G : ℝ → ℝ) :
    ∫ x in win l r, scaleDens c L a b x * G (b * c.at x + a) = ∫ z in {z | (z - a) / b ∈ winY c l r}, L.φ z * G z := by
  have hm : MeasurableSet (win l r ∩ late (start c)) := (measurable_win l r).inter (measurable_late _)
  have h1 : ∫ x in win l r, scaleDens c L a b x * G (b * c.at x + a) = ∫ x in win l r ∩ late (start c), scaleDens c L a b x * G (b * c.at x + a) := by
    refine setIntegral_eq_of_subset_of_forall_diff_eq_zero (measurable_win l r) inter_subset_left fun x hx => ?_
    have : ¬ start c < (x : EReal) := fun h => hx.2 ⟨hx.1, h⟩
    simp [scaleDens, this]
  have himg : (fun x => b * c.at x + a) '' (win l r ∩ late (start c)) = {z | (z - a) / b ∈ winY c l r} := by
    ext z; constructor
    · rintro ⟨x, ⟨hx, hs⟩, rfl⟩
      show back c ((b * c.at x + a - a) / b) ∈ win l r
      rwa [add_sub_cancel_right, mul_div_cancel_left₀ _ hb.ne', back_at hs]
    · intro hz
      exact ⟨back c ((z - a) / b), ⟨hz, back_start c _⟩, by simp only [at_back]; field_simp; ring⟩
  have hinj : InjOn (fun x => b * c.at x + a) (win l r ∩ late (start c)) := fun x hx y hy h => by
    have h : c.at x = c.at y := mul_left_cancel₀ hb.ne' (add_right_cancel h)
    rw [← back_at hx.2, ← back_at hy.2, h]
  rw [h1, ← himg, integral_image_eq_integral_abs_deriv_smul hm
    (fun x hx => (((at_hasDerivAt hx.2).const_mul b).add_const a).hasDerivWithinAt) hinj]
  refine setIntegral_congr_fun hm fun x hx => ?_
  simp only [smul_eq_mul]
  rw [scaleDens_eq hx.2, abs_of_pos (mul_pos hb (pace_pos hx.2))]; ring

end Surpyval.MultistateRatio
