import SurpyvalProofs.AdditiveNoLimit

/-!
# Additive hazards: a highest point over a closed and bounded set of baselines

Steps 4 and 5 of the proof of Theorem A3 of `docs/proofs/additive_distributional.rst`, for any family of baselines. Where the baseline's hazards and cumulative
hazards at the ages stay bounded, the coefficients of all points as good as a given one do (`coef_bounded`). So over a closed and bounded set of
baselines the log-likelihood has a highest point (`highest_on_compact`). In a limit of points that are as good as a given one no failure has the hazard 0
(`numbers_limit`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveCompact

open Surpyval.AdditiveDefinitions Surpyval.AdditiveNoLimit

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- The log-likelihood as a function of the units' hazards and cumulative hazards. -/
noncomputable def numLik (D : AddData ι p) (h H : ι → ℝ) : ℝ := ∑ i ∈ D.failed, D.n i * log (h i) - ∑ i, D.n i * H i

lemma logLik_num (D : AddData ι p) (B : Base) (β : Fin p → ℝ) : D.logLik B β = numLik D (D.haz B β) (D.cum B β) := rfl

/-- If the hazards and cumulative hazards have limits along a filter, those of the failures above 0 on the way, and the log-likelihood is not below `M` on the way,
then no failure has the hazard 0 in the limit, and the limit is not below `M` either. -/
lemma numbers_limit {D : AddData ι p} (hD : D.Legal) {X : Type*} {U : Filter X} [U.NeBot] {h H : X → ι → ℝ} {h' H' : ι → ℝ}
    (hh : ∀ i, Tendsto (fun x => h x i) U (𝓝 (h' i))) (hH : ∀ i, Tendsto (fun x => H x i) U (𝓝 (H' i)))
    (hpos : ∀ᶠ x in U, ∀ i ∈ D.failed, 0 < h x i) {M : ℝ} (hM : ∀ᶠ x in U, M ≤ numLik D (h x) (H x)) :
    (∀ i ∈ D.failed, 0 < h' i) ∧ M ≤ numLik D h' H' ∧ Tendsto (fun x => numLik D (h x) (H x)) U (𝓝 (numLik D h' H')) := by
  classical
  have hcum : Tendsto (fun x => ∑ i, D.n i * H x i) U (𝓝 (∑ i, D.n i * H' i)) := tendsto_finsetSum _ fun i _ => (hH i).const_mul _
  have h1 : ∀ i ∈ D.failed, 0 < h' i := by
    intro j hj
    by_contra hneg
    have hnn : 0 ≤ h' j := ge_of_tendsto (hh j) (hpos.mono fun x hx => (hx j hj).le)
    have h0 : h' j = 0 := le_antisymm (not_lt.1 hneg) hnn
    have h2 : Tendsto (fun x => h x j) U (𝓝[>] 0) := tendsto_nhdsWithin_iff.2 ⟨h0 ▸ hh j, hpos.mono fun x hx => hx j hj⟩
    have h3 : Tendsto (fun x => -(D.n j * log (h x j))) U atTop :=
      tendsto_neg_atBot_atTop.comp ((tendsto_log_nhdsGT_zero.comp h2).const_mul_atBot (hD.n_pos j))
    have h4 := sum_atTop D.failed (fun i x => -(D.n i * log (h x i))) (fun i hi => ?_) hj h3
    · have h5 := (hcum.eventually_const_lt (show ∑ i, D.n i * H' i - 1 < ∑ i, D.n i * H' i by linarith))
      obtain ⟨x, x1, x2, x3⟩ := (hM.and (h5.and (h4.eventually_gt_atTop (1 - ∑ i, D.n i * H' i - M)))).exists
      simp only [numLik] at x1
      rw [Finset.sum_neg_distrib] at x3
      linarith
    · refine ⟨-(D.n i * log (h' i + 1)), ?_⟩
      filter_upwards [(hh i).eventually_lt_const (lt_add_one _), hpos] with x x1 x2
      exact neg_le_neg (mul_le_mul_of_nonneg_left (log_le_log (x2 i hi) x1.le) (hD.n_pos i).le)
  have h2 : Tendsto (fun x => numLik D (h x) (H x)) U (𝓝 (numLik D h' H')) := by
    refine (tendsto_finsetSum _ fun i hi => ?_).sub hcum
    exact ((hh i).log (h1 i hi).ne').const_mul _
  exact ⟨h1, ge_of_tendsto h2 hM, h2⟩

/-- A log is below a line. -/
lemma log_line {c e : ℝ} (hc : 0 < c) (he : 0 ≤ e) {B : ℝ} (hB : 0 ≤ B) : log (B + 1 + e) ≤ c * e + (B + 1) * c - 1 - log c := by
  have h1 : 0 < B + 1 + e := by linarith
  have h2 := log_le_sub_one_of_pos (mul_pos hc h1)
  rw [log_mul hc.ne' h1.ne'] at h2
  linarith

omit [Fintype ι] in
/-- What a row adds where the baseline's numbers are at most `B`: at most a constant, less a share of `x e` where the covariates add. -/
lemma row_bound {D : AddData ι p} (hD : D.Legal) {B : ℝ} (hB : 0 ≤ B) (i : ι) : ∃ c, 0 ≤ c ∧ ∀ (F : Base) (β : Fin p → ℝ), F.haz (D.x i) ≤ B → 0 ≤ F.cum (D.x i) →
    D.Finite F β → part D F β i ≤ c - D.n i * D.x i / 2 * max (β ⬝ᵥ D.z i) 0 := by
  classical
  have hx := hD.x_pos i
  have hn := hD.n_pos i
  set c := |(B + 1) * (D.x i / 2) - 1 - log (D.x i / 2)| with hc
  refine ⟨D.n i * c, mul_nonneg hn.le (abs_nonneg _), fun F β h1 h2 hf => ?_⟩
  have h3 : (if i ∈ D.failed then log (D.haz F β i) else 0) ≤ D.x i / 2 * max (β ⬝ᵥ D.z i) 0 + c := by
    split_ifs with hi
    · have h4 := hf.2 i hi
      have h5 : D.haz F β i ≤ B + 1 + max (β ⬝ᵥ D.z i) 0 := by unfold AddData.haz; linarith [le_max_left (β ⬝ᵥ D.z i) 0]
      have h6 := log_line (c := D.x i / 2) (by positivity) (le_max_right (β ⬝ᵥ D.z i) 0) hB
      have h7 := le_abs_self ((B + 1) * (D.x i / 2) - 1 - log (D.x i / 2))
      linarith [log_le_log h4 h5]
    · have : 0 ≤ D.x i / 2 * max (β ⬝ᵥ D.z i) 0 := mul_nonneg (by positivity) (le_max_right _ _)
      linarith [abs_nonneg ((B + 1) * (D.x i / 2) - 1 - log (D.x i / 2))]
  have h4 : D.x i * max (β ⬝ᵥ D.z i) 0 ≤ D.cum F β i := by
    rcases le_total (β ⬝ᵥ D.z i) 0 with h | h
    · rw [max_eq_right h, mul_zero]; exact (hf.1 i).2
    · rw [max_eq_left h]; unfold AddData.cum; linarith
  have h5 : part D F β i ≤ D.n i * (D.x i / 2 * max (β ⬝ᵥ D.z i) 0 + c - D.x i * max (β ⬝ᵥ D.z i) 0) :=
    mul_le_mul_of_nonneg_left (by linarith) hn.le
  linarith

/-- **Step 4 of Theorem A3**: where the baseline's numbers are at most `B`, the coefficients of the points that are not below `M` are bounded. -/
lemma coef_bounded {D : AddData ι p} (hD : D.Legal) (hi : D.Independent) {B : ℝ} (hB : 0 ≤ B) (M : ℝ) : ∃ R : ℝ, ∀ (F : Base) (β : Fin p → ℝ),
    (∀ i, F.haz (D.x i) ≤ B ∧ 0 ≤ F.cum (D.x i) ∧ F.cum (D.x i) ≤ B) → D.Finite F β → M ≤ D.logLik F β → ‖β‖ ≤ R := by
  classical
  choose c hc0 hc using row_bound hD hB
  set S := ∑ i, c i with hS
  have hS0 : 0 ≤ S := Finset.sum_nonneg fun i _ => hc0 i
  -- each row's `e` is bounded
  let r : ι → ℝ := fun i => (S + |M|) / (D.n i * D.x i / 2) + B / D.x i
  have hr0 : ∀ i, 0 ≤ r i := fun i => by
    have := hD.x_pos i; have := hD.n_pos i; positivity
  have hrow : ∀ (F : Base) (β : Fin p → ℝ), (∀ i, F.haz (D.x i) ≤ B ∧ 0 ≤ F.cum (D.x i) ∧ F.cum (D.x i) ≤ B) → D.Finite F β → M ≤ D.logLik F β →
      ∀ i, |β ⬝ᵥ D.z i| ≤ r i := by
    intro F β hF hf hM i
    have hx := hD.x_pos i
    have hn := hD.n_pos i
    have h1 : ∀ j, part D F β j ≤ c j - D.n j * D.x j / 2 * max (β ⬝ᵥ D.z j) 0 := fun j => hc j F β (hF j).1 (hF j).2.1 hf
    have h2 : D.logLik F β ≤ S - D.n i * D.x i / 2 * max (β ⬝ᵥ D.z i) 0 := by
      rw [logLik_parts]
      refine (Finset.sum_le_sum fun j _ => h1 j).trans ?_
      rw [Finset.sum_sub_distrib]
      refine sub_le_sub_left (Finset.single_le_sum (f := fun j => D.n j * D.x j / 2 * max (β ⬝ᵥ D.z j) 0) (fun j _ => ?_) (Finset.mem_univ i)) _
      have := hD.x_pos j; have := hD.n_pos j
      exact mul_nonneg (by positivity) (le_max_right _ _)
    have h3 : max (β ⬝ᵥ D.z i) 0 ≤ (S + |M|) / (D.n i * D.x i / 2) := by
      rw [le_div_iff₀ (by positivity)]; linarith [neg_abs_le M]
    have h4 : -(B / D.x i) ≤ β ⬝ᵥ D.z i := by
      have := (hf.1 i).2
      unfold AddData.cum at this
      rw [← neg_div, div_le_iff₀ hx]; linarith [(hF i).2.2]
    have h5 : 0 ≤ B / D.x i := by positivity
    have h6 : 0 ≤ (S + |M|) / (D.n i * D.x i / 2) := by positivity
    exact abs_le.2 ⟨by simp only [r]; linarith, by simp only [r]; linarith [le_max_left (β ⬝ᵥ D.z i) 0]⟩
  -- so are the coefficients
  let φ : (Fin p → ℝ) →ₗ[ℝ] (ι → ℝ) :=
    { toFun := fun β i => β ⬝ᵥ D.z i, map_add' := fun a b => by ext i; simp [add_dotProduct], map_smul' := fun a b => by ext i; simp }
  have hker : LinearMap.ker φ = ⊥ := by
    rw [LinearMap.ker_eq_bot']
    exact fun β hβ => hi β fun i => congrFun hβ i
  obtain ⟨K, -, hK⟩ := φ.exists_antilipschitzWith hker
  refine ⟨K * ∑ i, r i, fun F β hF hf hM => ?_⟩
  have h1 := hK.le_mul_dist β 0
  rw [map_zero, dist_zero_right, dist_zero_right] at h1
  refine h1.trans (mul_le_mul_of_nonneg_left ?_ K.2)
  refine (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun i _ => hr0 i)).2 fun i => ?_
  exact (hrow F β hF hf hM i).trans (Finset.single_le_sum (f := r) (fun i _ => hr0 i) (Finset.mem_univ i))

/-- **Step 5 of Theorem A3**, for any family of baselines: over a closed and bounded set of them the log-likelihood has a highest point, if it is finite anywhere there. -/
theorem highest_on_compact {D : AddData ι p} (hD : D.Legal) (hi : D.Independent) {Θ : Type*} [PseudoMetricSpace Θ] {F : Θ → Base} {K : Set Θ} (hK : IsCompact K)
    (hh : ∀ i, ContinuousOn (fun θ => (F θ).haz (D.x i)) K) (hH : ∀ i, ContinuousOn (fun θ => (F θ).cum (D.x i)) K)
    (hc : ∀ θ ∈ K, ∀ i, 0 ≤ (F θ).cum (D.x i)) (hne : ∃ θ ∈ K, ∃ β, D.Finite (F θ) β) :
    ∃ θ ∈ K, ∃ β, D.Finite (F θ) β ∧ ∀ θ' ∈ K, ∀ β', D.Finite (F θ') β' → D.logLik (F θ') β' ≤ D.logLik (F θ) β := by
  classical
  obtain ⟨θ0, h0, β0, hf0⟩ := hne
  -- a bound for the baseline's numbers
  have hb : ∃ B : ℝ, 0 ≤ B ∧ ∀ θ ∈ K, ∀ i, (F θ).haz (D.x i) ≤ B ∧ 0 ≤ (F θ).cum (D.x i) ∧ (F θ).cum (D.x i) ≤ B := by
    have h1 : ∀ i, ∃ B : ℝ, ∀ θ ∈ K, (F θ).haz (D.x i) ≤ B ∧ (F θ).cum (D.x i) ≤ B := fun i => by
      obtain ⟨B1, b1⟩ := hK.bddAbove_image (hh i)
      obtain ⟨B2, b2⟩ := hK.bddAbove_image (hH i)
      exact ⟨max B1 B2, fun θ hθ => ⟨(b1 (mem_image_of_mem _ hθ)).trans (le_max_left _ _), (b2 (mem_image_of_mem _ hθ)).trans (le_max_right _ _)⟩⟩
    choose B hB using h1
    refine ⟨∑ i, |B i|, Finset.sum_nonneg fun i _ => abs_nonneg _, fun θ hθ i => ?_⟩
    have h2 : B i ≤ ∑ i, |B i| := (le_abs_self _).trans (Finset.single_le_sum (f := fun i => |B i|) (fun i _ => abs_nonneg _) (Finset.mem_univ i))
    exact ⟨(hB i θ hθ).1.trans h2, hc θ hθ i, (hB i θ hθ).2.trans h2⟩
  obtain ⟨B, hB0, hB⟩ := hb
  obtain ⟨R, hR⟩ := coef_bounded hD hi hB0 (D.logLik (F θ0) β0)
  set T : Set (Θ × (Fin p → ℝ)) := {q | q.1 ∈ K ∧ D.Finite (F q.1) q.2 ∧ D.logLik (F θ0) β0 ≤ D.logLik (F q.1) q.2} with hT
  -- limits of hazards and cumulative hazards
  have lim : ∀ (u : ℕ → Θ × (Fin p → ℝ)) (q : Θ × (Fin p → ℝ)), (∀ n, (u n).1 ∈ K) → q.1 ∈ K → Tendsto u atTop (𝓝 q) →
      (∀ i, Tendsto (fun n => D.haz (F (u n).1) (u n).2 i) atTop (𝓝 (D.haz (F q.1) q.2 i))) ∧
        ∀ i, Tendsto (fun n => D.cum (F (u n).1) (u n).2 i) atTop (𝓝 (D.cum (F q.1) q.2 i)) := by
    intro u q hu hq hlim
    have h1 : Tendsto (fun n => (u n).1) atTop (𝓝[K] q.1) :=
      tendsto_nhdsWithin_iff.2 ⟨(continuous_fst.tendsto q).comp hlim, Eventually.of_forall hu⟩
    have h2 : ∀ i, Tendsto (fun n => (u n).2 ⬝ᵥ D.z i) atTop (𝓝 (q.2 ⬝ᵥ D.z i)) := fun i =>
      ((show Continuous fun q : Θ × (Fin p → ℝ) => q.2 ⬝ᵥ D.z i from (continuous_snd.dotProduct continuous_const)).tendsto q).comp hlim
    exact ⟨fun i => ((hh i q.1 hq).tendsto.comp h1).add (h2 i), fun i => ((hH i q.1 hq).tendsto.comp h1).add ((h2 i).const_mul _)⟩
  have hTc : IsCompact T := by
    rw [isCompact_iff_isSeqCompact]
    intro u hu
    have h1 : ∀ n, u n ∈ K ×ˢ Metric.closedBall (0 : Fin p → ℝ) R := fun n =>
      ⟨(hu n).1, mem_closedBall_zero_iff.2 (hR _ _ (hB _ (hu n).1) (hu n).2.1 (hu n).2.2)⟩
    obtain ⟨q, hq, φ, hφ, hlim⟩ := (hK.prod (isCompact_closedBall _ _)).tendsto_subseq h1
    obtain ⟨l1, l2⟩ := lim (u ∘ φ) q (fun n => (hu _).1) hq.1 hlim
    obtain ⟨k1, k2, -⟩ := numbers_limit hD l1 l2 (Eventually.of_forall fun n => (hu (φ n)).2.1.2) (Eventually.of_forall fun n => (hu (φ n)).2.2)
    exact ⟨q, ⟨hq.1, ⟨fun i => ⟨ge_of_tendsto' (l1 i) fun n => ((hu (φ n)).2.1.1 i).1, ge_of_tendsto' (l2 i) fun n => ((hu (φ n)).2.1.1 i).2⟩, k1⟩, k2⟩, φ, hφ, hlim⟩
  have hTn : T.Nonempty := ⟨(θ0, β0), h0, hf0, le_rfl⟩
  have hcont : ContinuousOn (fun q : Θ × (Fin p → ℝ) => D.logLik (F q.1) q.2) T := by
    rw [continuousOn_iff_continuous_domRestrict]
    refine continuous_iff_seqContinuous.2 fun u q hlim => ?_
    have hlim' : Tendsto (fun n => (u n : Θ × (Fin p → ℝ))) atTop (𝓝 (q : Θ × (Fin p → ℝ))) := (continuous_subtypeVal.tendsto q).comp hlim
    obtain ⟨l1, l2⟩ := lim (fun n => (u n : Θ × (Fin p → ℝ))) q (fun n => (u n).2.1) q.2.1 hlim'
    exact (numbers_limit hD l1 l2 (Eventually.of_forall fun n => (u n).2.2.1.2) (Eventually.of_forall fun n => (u n).2.2.2)).2.2
  obtain ⟨q, hq, hmax⟩ := hTc.exists_isMaxOn hTn hcont
  refine ⟨q.1, hq.1, q.2, hq.2.1, fun θ' hθ' β' hf' => ?_⟩
  rcases le_total (D.logLik (F θ0) β0) (D.logLik (F θ') β') with h | h
  · exact isMaxOn_iff.1 hmax (θ', β') ⟨hθ', hf', h⟩
  · exact h.trans hq.2.2

end Surpyval.AdditiveCompact

#print axioms Surpyval.AdditiveCompact.highest_on_compact
