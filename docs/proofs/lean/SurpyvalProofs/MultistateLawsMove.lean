import SurpyvalProofs.MultistateLawsStretch

/-!
# Causes with a law each, and windows: laws that can be moved along the ages

What parts 2 and 3 of Theorem 25 of `docs/proofs/multistate.rst` rest on. If the law of every cause can be moved along the ages, by a factor or by a
shift, the chances `p k` that the first failure is from `k` and by the age `τ` can be made any numbers above 0 with a sum below 1
(`moves_reach`). The page moves one law after the other, over and over; here the places are taken for which no chance is above what is asked and the sum
of the places is highest, which comes to the same.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateLaws

/-- The two ways to move a life `T`: to `T e ^ (-μ)`, or to `T - μ`. -/
inductive Move
  | factor
  | shift

/-- What has to be at the age `y` before the move, to be at `y` after it. -/
noncomputable def Move.from : Move → ℝ → ℝ → ℝ
  | .factor, μ, y => exp μ * y
  | .shift, μ, y => y + μ

/-- The age to which `x` is moved. -/
noncomputable def Move.to : Move → ℝ → ℝ → ℝ
  | .factor, μ, x => exp (-μ) * x
  | .shift, μ, x => x - μ

/-- How much closer together the ages are after the move. -/
noncomputable def Move.close : Move → ℝ → ℝ
  | .factor, μ => exp μ
  | .shift, _ => 1

/-- The density after the move. -/
noncomputable def Move.law (M : Move) (μ : ℝ) (f : ℝ → ℝ) (y : ℝ) : ℝ := M.close μ * f (M.from μ y)

/-- The start of the support that the move keeps: 0 for a factor, none for a shift. -/
noncomputable def Move.start : Move → EReal
  | .factor => ((0 : ℝ) : EReal)
  | .shift => ⊥

namespace Move
variable (M : Move) {f : ℝ → ℝ} {μ : ℝ}

lemma close_pos (μ : ℝ) : 0 < M.close μ := by cases M <;> simp [close, exp_pos]

lemma from_to (μ x : ℝ) : M.from μ (M.to μ x) = x := by
  cases M
  · simp only [Move.from, Move.to]; rw [← mul_assoc, ← exp_add]; simp
  · simp [Move.from, Move.to]

lemma to_from (μ x : ℝ) : M.to μ (M.from μ x) = x := by
  cases M
  · simp only [Move.from, Move.to]; rw [← mul_assoc, ← exp_add]; simp
  · simp [Move.from, Move.to]

lemma from_mono (μ : ℝ) : StrictMono (M.from μ) := by
  cases M
  · exact fun _ _ h => mul_lt_mul_of_pos_left h (exp_pos μ)
  · exact fun _ _ h => add_lt_add_left h μ

lemma from_continuous : Continuous fun p : ℝ × ℝ => M.from p.1 p.2 := by
  cases M <;> simp only [Move.from] <;> fun_prop

lemma to_continuous : Continuous fun p : ℝ × ℝ => M.to p.1 p.2 := by
  cases M <;> simp only [Move.to] <;> fun_prop

lemma start_from {y : ℝ} : M.start < (M.from μ y : EReal) ↔ M.start < (y : EReal) := by
  cases M
  · simp only [Move.start, Move.from, EReal.coe_lt_coe_iff]
    exact mul_pos_iff_of_pos_left (exp_pos μ)
  · simp [Move.start]

/-- The rule for a change of the variable. -/
lemma integral (μ : ℝ) (g : ℝ → ℝ) : ∫ y, M.close μ * g (M.from μ y) = ∫ x, g x := by
  rw [integral_const_mul]
  cases M
  · simp only [Move.from, Move.close]
    rw [Measure.integral_comp_mul_left, abs_of_pos (inv_pos.mpr (exp_pos μ)), smul_eq_mul, ← mul_assoc, mul_inv_cancel₀ (exp_pos μ).ne', one_mul]
  · simp only [Move.from, Move.close]
    rw [one_mul, integral_add_right_eq_self (f := g)]

lemma integrable (hf : Integrable f) : Integrable (M.law μ f) := by
  unfold Move.law
  refine Integrable.const_mul ?_ _
  cases M
  · exact hf.comp_mul_left' (exp_pos μ).ne'
  · exact hf.comp_add_right μ

lemma life (h : Life M.start f) : Life M.start (M.law μ f) where
  int := M.integrable h.int
  one := by have := M.integral μ f; rw [h.one] at this; exact this
  pos y hy := mul_pos (M.close_pos μ) (h.pos _ (M.start_from.mpr hy))
  zero y hy := by rw [Move.law, h.zero _ (not_lt.mp fun hc => absurd (M.start_from.mp hc) (not_lt.mpr hy)), mul_zero]
  start := h.start

/-- After the move the survival at `y` is what it was at the age from which `y` came. -/
lemma surv (f : ℝ → ℝ) (μ y : ℝ) : surv (M.law μ f) y = surv f (M.from μ y) := by
  simp only [MultistateLaws.surv, late_coe]
  rw [← integral_indicator measurableSet_Ioi, ← integral_indicator measurableSet_Ioi]
  refine (integral_congr_ae (ae_of_all _ fun x => ?_)).trans (M.integral μ _)
  by_cases hx : y < x
  · simp [indicator, hx, (M.from_mono μ) hx, Move.law]
  · simp [indicator, hx, not_lt.mpr ((M.from_mono μ).monotone (not_lt.mp hx))]

lemma atTop {y : ℝ} (hy : M.start < (y : EReal)) : Tendsto (fun μ => M.from μ y) atTop atTop := by
  cases M
  · exact tendsto_exp_atTop.atTop_mul_const (EReal.coe_lt_coe_iff.mp hy)
  · exact tendsto_atTop_add_const_left _ _ tendsto_id

/-- A law moved out of reach: the survival at `y` tends to 1. -/
lemma surv_atBot (h : Life M.start f) (y : ℝ) : Tendsto (fun μ => MultistateLaws.surv f (M.from μ y)) atBot (𝓝 1) := by
  cases M
  · have h1 : Tendsto (fun μ => exp μ * y) atBot (𝓝 (0 * y)) := tendsto_exp_atBot.mul_const y
    rw [zero_mul] at h1
    have h2 := (h.surv_continuous.tendsto 0).comp h1
    rwa [show MultistateLaws.surv f ((0 : ℝ) : EReal) = 1 from h.surv_start le_rfl] at h2
  · exact h.surv_atBot.comp (tendsto_atBot_add_const_left _ _ tendsto_id)

/-- One move after another. -/
lemma law_law (μ ν : ℝ) (f : ℝ → ℝ) : M.law μ (M.law ν f) = M.law (ν + μ) f := by
  funext y
  cases M
  · simp only [Move.law, Move.from, Move.close, exp_add]; ring_nf
  · simp only [Move.law, Move.from, Move.close]; ring_nf

lemma law_zero (f : ℝ → ℝ) : M.law 0 f = f := by
  funext y; cases M <;> simp [Move.law, Move.from, Move.close]

end Move

variable {K : Type*} [Fintype K] [DecidableEq K]

/-- Every law moved to a place of its own. -/
noncomputable def moveAll (M : K → Move) (μ : K → ℝ) (f : K → ℝ → ℝ) : K → ℝ → ℝ := fun k => (M k).law (μ k) (f k)

variable {M : K → Move} {f : K → ℝ → ℝ}

omit [Fintype K] [DecidableEq K] in
lemma moveAll_life (h : ∀ k, Life (M k).start (f k)) (μ : K → ℝ) (k : K) : Life (M k).start (moveAll M μ f k) := (M k).life (h k)

/-- The chance that the first failure is from `k` and by the age `τ`. -/
noncomputable def byAge (f : K → ℝ → ℝ) (τ : ℝ) (k : K) : ℝ := chance f (.within ⊥ τ k)

lemma byAge_moved (τ : ℝ) (k : K) (μ : K → ℝ) :
    byAge (moveAll M μ f) τ k = ∫ x, (Iic ((M k).from (μ k) τ)).indicator
      (fun x => f k x * ∏ j ∈ Finset.univ.erase k, surv (f j) ((M j).from (μ j) ((M k).to (μ k) x))) x := by
  have hw : win ⊥ (τ : EReal) = Iic τ := by ext y; simp [win]
  rw [byAge, chance, hw, ← integral_indicator measurableSet_Iic]
  refine (integral_congr_ae (ae_of_all _ fun y => ?_)).trans ((M k).integral (μ k) _)
  by_cases hy : y ≤ τ
  · have h1 : (M k).from (μ k) y ≤ (M k).from (μ k) τ := ((M k).from_mono _).monotone hy
    simp only [indicator, mem_Iic, hy, h1, ite_true, (M k).to_from]
    simp only [others, moveAll, Move.surv]
    simp only [Move.law]; ring
  · have h1 : ¬ (M k).from (μ k) y ≤ (M k).from (μ k) τ := fun h => hy (((M k).from_mono _).le_iff_le.mp h)
    simp [indicator, hy, h1]

/-- It is continuous in the places of the laws. -/
lemma byAge_continuous (h : ∀ k, Life (M k).start (f k)) (τ : ℝ) (k : K) : Continuous fun μ : K → ℝ => byAge (moveAll M μ f) τ k := by
  rw [show (fun μ : K → ℝ => byAge (moveAll M μ f) τ k) = _ from funext fun μ => byAge_moved (M := M) (f := f) τ k μ]
  refine continuous_iff_continuousAt.mpr fun μ₀ => ?_
  have hc : ∀ (μ : K → ℝ), Continuous fun x : ℝ => ∏ j ∈ Finset.univ.erase k, surv (f j) ((M j).from (μ j) ((M k).to (μ k) x)) := fun μ =>
    continuous_finsetProd _ fun j _ => (h j).surv_continuous.comp ((M j).from_continuous.comp
      (continuous_const.prodMk ((M k).to_continuous.comp (continuous_const.prodMk continuous_id))))
  refine continuousAt_of_dominated (bound := f k) (Eventually.of_forall fun μ => ?_) (Eventually.of_forall fun μ => ae_of_all _ fun x => ?_) (h k).int ?_
  · exact ((h k).int.aestronglyMeasurable.mul (hc μ).aestronglyMeasurable).indicator measurableSet_Iic
  · have h0 := (h k).nonneg x
    by_cases hx : x ∈ Iic ((M k).from (μ k) τ)
    · rw [indicator_of_mem hx, Real.norm_eq_abs, abs_of_nonneg (mul_nonneg h0 (Finset.prod_nonneg fun j _ => (h j).surv_nonneg _))]
      exact mul_le_of_le_one_right h0 (Finset.prod_le_one₀ (fun j _ => (h j).surv_nonneg _) fun j _ => (h j).surv_le_one _)
    · rw [indicator_of_notMem hx]; simpa using h0
  · have hne : ∀ᵐ x : ℝ, x ≠ (M k).from (μ₀ k) τ := by simp [ae_iff]
    filter_upwards [hne] with x hx
    have hτ : Continuous fun μ : K → ℝ => (M k).from (μ k) τ :=
      (M k).from_continuous.comp (f := fun μ : K → ℝ => (μ k, τ)) (by fun_prop)
    have hin : ContinuousAt (fun μ : K → ℝ => f k x * ∏ j ∈ Finset.univ.erase k, surv (f j) ((M j).from (μ j) ((M k).to (μ k) x))) μ₀ :=
      (continuous_const.mul (continuous_finsetProd _ fun j _ => (h j).surv_continuous.comp ((M j).from_continuous.comp
        ((continuous_apply j).prodMk ((M k).to_continuous.comp ((continuous_apply k).prodMk continuous_const)))))).continuousAt
    rcases lt_or_gt_of_ne hx with hx | hx
    · refine hin.congr ?_
      filter_upwards [hτ.continuousAt.eventually (lt_mem_nhds hx)] with μ hμ
      simp [indicator, hμ.le]
    · refine (continuousAt_const (y := (0 : ℝ))).congr ?_
      filter_upwards [hτ.continuousAt.eventually (gt_mem_nhds hx)] with μ hμ
      simp [indicator, not_le.mpr hμ]

/-- The chances of the causes by `τ`, and that of being free of all then, add to 1. -/
lemma byAge_sum {st : K → EReal} {F : K → ℝ → ℝ} (h : ∀ k, Life (st k) (F k)) (τ : ℝ) : (∑ k, byAge F τ k) + free F τ = 1 := by
  have := free_split h (bot_le : (⊥ : EReal) ≤ τ)
  rw [free_bot h] at this
  exact this.symm

/-- **What Theorem 25 rests on**: whatever the shapes of the laws, each can be moved so that the chances of the causes by `τ` are any numbers above 0
with a sum below 1. -/
theorem moves_reach (h : ∀ k, Life (M k).start (f k)) {τ : ℝ} (hτ : ∀ k, (M k).start < τ) {p : K → ℝ} (hp : ∀ k, 0 < p k) (hs : ∑ k, p k < 1) :
    ∃ μ : K → ℝ, ∀ k, byAge (moveAll M μ f) τ k = p k := by
  have hl := fun μ => moveAll_life h μ
  -- far enough on one side a cause has too much, and on the other too little
  have hB : ∀ k, ∃ B, surv (f k) ((M k).from B τ) < 1 - ∑ k, p k := fun k =>
    (((h k).surv_atTop.comp ((M k).atTop (hτ k))).eventually (gt_mem_nhds (by linarith))).exists
  have hN : ∀ k, ∃ N, 1 - p k < surv (f k) ((M k).from N τ) := fun k =>
    (((M k).surv_atBot (h k) τ).eventually (lt_mem_nhds (by linarith [hp k]))).exists
  choose B hB using hB
  choose N hN using hN
  have anti : ∀ k {μ ν : ℝ}, μ ≤ ν → ∀ y : ℝ, (M k).start < y → surv (f k) ((M k).from ν y) ≤ surv (f k) ((M k).from μ y) := fun k μ ν hμν y hy => by
    refine (h k).surv_anti (EReal.coe_le_coe_iff.mpr ?_)
    cases e : M k with
    | factor =>
      rw [e] at hy
      exact mul_le_mul_of_nonneg_right (exp_le_exp.mpr hμν) (EReal.coe_lt_coe_iff.mp hy).le
    | shift => exact add_le_add le_rfl hμν
  have hNB : ∀ k, N k ≤ B k := fun k => by
    by_contra hc
    have h1 := anti k (not_le.mp hc).le τ (hτ k)
    have h2 := Finset.single_le_sum (fun j _ => (hp j).le) (Finset.mem_univ k)
    linarith [hB k, hN k]
  set D : Set (K → ℝ) := Icc N B ∩ ⋂ k, {μ | byAge (moveAll M μ f) τ k ≤ p k}
  have hD : IsCompact D := isCompact_Icc.inter_right (isClosed_iInter fun k => isClosed_le (byAge_continuous h τ k) continuous_const)
  have hND : N ∈ D := by
    refine ⟨⟨le_rfl, hNB⟩, mem_iInter.mpr fun k => ?_⟩
    have h1 := within_le (hl N) k (bot_le : (⊥ : EReal) ≤ τ)
    rw [(hl N k).surv_bot, others_bot (hl N), mul_one] at h1
    have h2 : surv (moveAll M N f k) τ = surv (f k) ((M k).from (N k) τ) := (M k).surv _ _ _
    rw [h2] at h1
    show chance _ _ ≤ _
    linarith [hN k]
  obtain ⟨m, hm, hmax⟩ := hD.exists_isMaxOn ⟨N, hND⟩ (f := fun μ : K → ℝ => ∑ k, μ k) (by fun_prop)
  obtain ⟨hbox, hle⟩ := hm
  have hle : ∀ k, byAge (moveAll M m f) τ k ≤ p k := fun k => mem_iInter.mp hle k
  refine ⟨m, fun k => le_antisymm (hle k) (not_lt.mp fun hlt => ?_)⟩
  -- else the law of `k` could be moved a little further
  have hmB : m k < B k := by
    by_contra hc
    have h1 := anti k (not_lt.mp hc) τ (hτ k)
    have h2 := byAge_sum (hl m) τ
    have h3 : free (moveAll M m f) τ ≤ surv (moveAll M m f k) τ := by
      rw [free_eq _ k]; exact mul_le_of_le_one_right ((hl m k).surv_nonneg _) (others_le_one (hl m) k _)
    have h4 : surv (moveAll M m f k) τ = surv (f k) ((M k).from (m k) τ) := (M k).surv _ _ _
    have h5 : ∑ k, byAge (moveAll M m f) τ k ≤ ∑ k, p k := Finset.sum_le_sum fun k _ => hle k
    linarith [hB k]
  have hcont : Continuous fun x : ℝ => Function.update m k x := continuous_const.update k continuous_id
  have hnear : ∀ᶠ x in 𝓝 (m k), byAge (moveAll M (Function.update m k x) f) τ k < p k := by
    have := ((byAge_continuous h τ k).comp hcont).continuousAt (x := m k)
    refine this.eventually (gt_mem_nhds ?_)
    simpa using hlt
  obtain ⟨x, ⟨h1, h2⟩, h3⟩ := ((hnear.and (gt_mem_nhds hmB)).filter_mono nhdsWithin_le_nhds |>.and
    (self_mem_nhdsWithin : Ioi (m k) ∈ 𝓝[>] (m k))).exists
  have h3 : m k < x := h3
  have hin : Function.update m k x ∈ D := by
    refine ⟨⟨fun j => ?_, fun j => ?_⟩, mem_iInter.mpr fun j => ?_⟩
    · by_cases hj : j = k
      · subst hj; simpa using (hbox.1 j).trans h3.le
      · simpa [Function.update_of_ne hj] using hbox.1 j
    · by_cases hj : j = k
      · subst hj; simpa using h2.le
      · simpa [Function.update_of_ne hj] using hbox.2 j
    · by_cases hj : j = k
      · subst hj; exact h1.le
      · -- the others lose by it
        refine le_trans ?_ (hle j)
        refine setIntegral_mono_on (first_integrable (hl _) j).integrableOn (first_integrable (hl _) j).integrableOn (measurable_win _ _) fun y _ => ?_
        have e : moveAll M (Function.update m k x) f j = moveAll M m f j := by simp [moveAll, Function.update_of_ne hj]
        rw [e]
        refine mul_le_mul_of_nonneg_left (Finset.prod_le_prod₀ (fun i _ => (hl _ i).surv_nonneg _) fun i _ => ?_) ((hl m j).nonneg y)
        by_cases hi : i = k
        · subst hi
          have e1 : surv (moveAll M (Function.update m i x) f i) y = surv (f i) ((M i).from x y) := by
            simp only [moveAll, Function.update_self]; exact (M i).surv _ _ _
          have e2 : surv (moveAll M m f i) y = surv (f i) ((M i).from (m i) y) := (M i).surv _ _ _
          rcases lt_or_ge (M i).start (y : EReal) with hy | hy
          · rw [e1, e2]; exact anti i h3.le y hy
          · rw [(hl _ i).surv_start hy, (hl _ i).surv_start hy]
        · simp [moveAll, Function.update_of_ne hi]
  have h4 := hmax hin
  simp only [mem_ofPred_eq] at h4
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k), ← Finset.add_sum_erase _ m (Finset.mem_univ k), Function.update_self,
    Finset.sum_congr rfl fun j hj => Function.update_of_ne (Finset.ne_of_mem_erase hj) x m] at h4
  linarith

end Surpyval.MultistateLaws

#print axioms Surpyval.MultistateLaws.moves_reach
