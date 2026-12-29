import SurpyvalProofs.PhOneCurveGroups

/-!
# One curve, with or without a number for the level

Theorems 2, 4 and 6 of `docs/proofs/ph_one_curve.rst` at one held shape, where the log rate of a unit with the covariates `z` is `v z k` for any linear `v z`: `k.1 + k.2 ⬝ᵥ z` for a model with a number for the level, and `k ⬝ᵥ z` for one without. This is what Theorem 9 needs (`PhOneCurveBaseline.lean`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.PhOneCurveForms

open Surpyval.PhOneCurveRows Surpyval.PhOneCurveSmooth Surpyval.PhOneCurveGroups

variable {p : ℕ} {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E] {rows : List (PHRow p)} {v : (Fin p → ℝ) → E →L[ℝ] ℝ}

/-- The log-likelihood at the shape `b`. -/
noncomputable def formLik (rows : List (PHRow p)) (v : (Fin p → ℝ) → E →L[ℝ] ℝ) (b : ℝ) (k : E) : ℝ := (rows.map fun r => r.row.inLogRate b (v r.z k)).sum

/-- Full rank: no `k` but 0 gives 0 for every row that says something. -/
def FormRank (rows : List (PHRow p)) (v : (Fin p → ℝ) → E →L[ℝ] ℝ) : Prop := ∀ k, (∀ r ∈ rows, r.row.Says → v r.z k = 0) → k = 0

/-- The condition of Corollary 1 (b): no `κ` but 0 is at most 0 for each row that starts inside and at least 0 for each that ends inside a window without an end. -/
def FormNotSeparated (rows : List (PHRow p)) (v : (Fin p → ℝ) → E →L[ℝ] ℝ) : Prop := ∀ k, (∀ r ∈ rows, (r.row.StartsInside → v r.z k ≤ 0) ∧ (r.row.EndsOpen → 0 ≤ v r.z k)) → k = 0

omit [FiniteDimensional ℝ E] in
lemma formLik_groups (b : ℝ) (k : E) : formLik rows v b k = ∑ z ∈ values rows, rateLik (groupRows rows z) b (exp (v z k)) := by
  obtain ⟨Z, hZ, e⟩ := rowsLik_groups rows
  have : Z = values rows := Finset.ext fun z => by rw [hZ, mem_values]
  rw [← this]; exact e b fun z => exp (v z k)

omit [FiniteDimensional ℝ E] in
lemma formLik_values (b : ℝ) (k : E) : formLik rows v b k = ∑ z ∈ values rows, oneValue rows b z (v z k) := formLik_groups b k

omit [FiniteDimensional ℝ E] in
/-- **Theorem 4** (and 2) for any linear log rates: with (3) the log-likelihood is strictly concave. -/
theorem form_strictConcave (h : ∀ r ∈ rows, r.row.Legal) (hf : FormRank rows v) {b : ℝ} (hb : 0 < b) (hm : SameCovariatesRule rows b) : StrictConcaveOn ℝ univ (formLik rows v b) := by
  refine ⟨convex_univ, fun k _ k' _ hne s t hs ht hst => ?_⟩
  obtain ⟨r, hr, hsay, hd⟩ : ∃ r ∈ rows, r.row.Says ∧ v r.z k ≠ v r.z k' := by
    by_contra hcon
    push Not at hcon
    exact hne (sub_eq_zero.1 (hf (k - k') fun r hrr hs => by rw [map_sub, hcon r hrr hs, sub_self]))
  rw [formLik_values, formLik_values, formLik_values, Finset.smul_sum, Finset.smul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_lt_sum (fun z hz => ?_) ⟨r.z, mem_values.2 ⟨r, hr, rfl⟩, ?_⟩
  · rw [map_add, map_smul, map_smul]; exact (one_value_concave h hb (hm z (mem_values.1 hz))).1.2 (mem_univ _) (mem_univ _) hs.le ht.le hst
  · rw [map_add, map_smul, map_smul]; exact ((one_value_concave h hb (hm _ ⟨r, hr, rfl⟩)).2 ⟨r.row, mem_groupRows.2 ⟨r, hr, rfl, rfl⟩, hsay⟩).2 (mem_univ _) (mem_univ _) hd hs ht hst

omit [FiniteDimensional ℝ E] in
lemma formLik_continuous (h : ∀ r ∈ rows, r.row.Legal) {b : ℝ} (hb : 0 < b) : Continuous (formLik rows v b) := by
  refine continuous_list_sum _ fun r hr => ?_
  have c : Continuous (r.row.inLogRate b) := continuous_iff_continuousAt.2 fun s => by
    have a := (row_analytic (h r hr) (e := (b, s)) hb).continuousAt
    have g : ContinuousAt (fun s : ℝ => (b, s)) s := (continuous_const.prodMk continuous_id).continuousAt
    exact ContinuousAt.comp (g := fun e : ℝ × ℝ => r.row.inLogRate e.1 e.2) (f := fun s : ℝ => (b, s)) (x := s) a g
  exact c.comp (v r.z).continuous

/-- With (3) no value falls along a direction as in Corollary 1 (b). -/
lemma value_not_falls (h : ∀ r ∈ rows, r.row.Legal) {b : ℝ} (hb : 0 < b) {z : Fin p → ℝ} (hm : middles (groupRows rows z) b ≤ 0) {w : ℝ} (hw : ∀ r ∈ rows, r.z = z → (r.row.StartsInside → w ≤ 0) ∧ (r.row.EndsOpen → 0 ≤ w)) (s : ℝ) :
    oneValue rows b z s ≤ oneValue rows b z (s + w) := by
  have mem : ∀ row ∈ groupRows rows z, row.Legal ∧ (row.StartsInside → w ≤ 0) ∧ (row.EndsOpen → 0 ≤ w) := fun row hrow => by
    obtain ⟨r, hr, e, rfl⟩ := mem_groupRows.1 hrow; exact ⟨h r hr, (hw r hr e).1, (hw r hr e).2⟩
  rcases lt_or_ge w 0 with hneg | hpos
  · -- no row ends inside a window without an end
    obtain ⟨m, hlow⟩ := list_low (l := groupRows rows z) (F := fun row s => row.inLogRate b s) fun row hrow => low_rate (mem row hrow).1 hb fun hcon => absurd ((mem row hrow).2.2 hcon) (not_le.2 hneg)
    exact antitone_of_bounded_left (one_value_concave h hb (hm)).1 hlow (by linarith)
  · rcases hpos.eq_or_lt with h0 | hpos
    · rw [← h0, add_zero]
    -- no row starts inside, so that each has the middle rule
    have start : ∀ row ∈ groupRows rows z, row.start = row.l := fun row hrow => by
      have hl := (mem row hrow).1
      have hs : ¬row.StartsInside := fun hcon => absurd ((mem row hrow).2.1 hcon) (not_le.2 hpos)
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | failedAt x => exact absurd hl.2.2.1 hs
      | running x => exact le_antisymm (not_lt.1 hs) hl.2.2.1
      | failedBy x => rfl
      | failedBetween a x => exact le_antisymm (not_lt.1 hs) hl.2.2.1
    have order : ∀ row ∈ groupRows rows z, ∀ q r : ℝ, row.stop = q → row.r = r → q ≤ r ∧ 0 ≤ q := fun row hrow q r hq hr => by
      obtain ⟨o1, o2, o3, o4⟩ := Row.ordered (mem row hrow).1 hq hr; exact ⟨o4, o1.trans (o2.trans o3)⟩
    have nonneg : ∀ row ∈ groupRows rows z, 0 ≤ row.middles b := fun row hrow => by
      unfold Row.middles
      split
      · rename_i r q hr hq
        obtain ⟨o1, o2⟩ := order row hrow q r hq hr
        have := rpow_le_rpow o2 o1 hb.le
        rw [start row hrow]; exact mul_nonneg (mem row hrow).1.1.le (by linarith)
      · rw [start row hrow]; simp
    have zero : ∀ row ∈ groupRows rows z, row.middles b ≤ 0 := fun row hrow => by
      have := List.single_le_sum (l := (groupRows rows z).map fun row => row.middles b) (fun x hx => by obtain ⟨row, hr, rfl⟩ := List.mem_map.1 hx; exact nonneg row hr) (row.middles b) (List.mem_map.2 ⟨row, hrow, rfl⟩)
      exact this.trans (hm)
    refine List.sum_le_sum fun row hrow => ruled_not_falls (mem row hrow).1 hb (fun q r hq hr => ?_) (mem row hrow).2.1 (mem row hrow).2.2 _
    have := zero row hrow
    unfold Row.middles at this; rw [hr, hq] at this
    have := nonpos_of_mul_nonpos_right this (mem row hrow).1.1
    linarith

/-- **Theorem 4** (and 2) for any linear log rates, when there is a highest point. -/
theorem form_best_iff (h : ∀ r ∈ rows, r.row.Legal) (hf : FormRank rows v) {b : ℝ} (hb : 0 < b) (hm : SameCovariatesRule rows b) : (∃ k, Highest (formLik rows v b) univ k) ↔ FormNotSeparated rows v := by
  have hc := form_strictConcave h hf hb hm
  constructor
  · rintro ⟨k, hk⟩ κ hdir
    by_contra hne
    have h1 : formLik rows v b k ≤ formLik rows v b (k + κ) := by
      rw [formLik_values, formLik_values]
      refine Finset.sum_le_sum fun z hz => ?_
      rw [map_add]
      exact value_not_falls h hb (hm z (mem_values.1 hz)) (fun r hr e => by have := hdir r hr; rwa [e] at this) _
    have h2 := hk.lt hc (mem_univ (k + κ)) fun he => hne (by simpa using he)
    exact absurd h1 (not_le.2 h2)
  · intro hsep
    refine exists_highest_of_lines hc.concaveOn (formLik_continuous h hb) fun d hd => ?_
    have hex : ∃ r ∈ rows, (r.row.StartsInside ∧ 0 < v r.z d) ∨ (r.row.EndsOpen ∧ v r.z d < 0) := by
      by_contra hcon
      push Not at hcon
      exact hd (hsep d fun r hrr => hcon r hrr)
    have hlim : Tendsto (fun t : ℝ => formLik rows v b (t • d)) atTop atBot := by
      have e : ∀ (t : ℝ) (z : Fin p → ℝ), v z (t • d) = v z d * t := fun t z => by rw [map_smul, smul_eq_mul, mul_comm]
      simp only [formLik, e]
      refine sum_atBot (F := fun r t => r.row.inLogRate b (v r.z d * t)) (fun r hrr => ⟨r.row.most b b, fun t => Row.le_most (h r hrr) (scaleAt_pos (exp_pos _)) hb le_rfl⟩) ?_
      obtain ⟨r, hrr, ⟨hs, hv⟩ | ⟨hs, hv⟩⟩ := hex
      · exact ⟨r, hrr, (ruled_atTop (h r hrr) hb hs).comp (tendsto_id.const_mul_atTop hv)⟩
      · exact ⟨r, hrr, (row_atBot (h r hrr) hs.2 hb hs.1).comp (tendsto_id.const_mul_atTop_of_neg hv)⟩
    obtain ⟨t, ht, ht0⟩ := ((hlim.eventually_lt_atBot (formLik rows v b 0)).and (eventually_gt_atTop 0)).exists
    exact ⟨t, ht0, ht⟩

/-! ## Theorem 6 at one shape -/

/-- With as many values of the covariates as numbers in `k`, any numbers for the values are those of one `k`. -/
lemma form_equiv (hf : FormRank rows v) (hcard : (values rows).card = Module.finrank ℝ E) : ∃ T : E ≃L[ℝ] (values rows → ℝ), ∀ k z, T k z = v z k := by
  let L : E →ₗ[ℝ] (values rows → ℝ) := LinearMap.pi fun z => (v z).toLinearMap
  have inj : Function.Injective L := by
    rw [injective_iff_map_eq_zero]
    exact fun k hk => hf k fun r hr _ => congrFun hk ⟨r.z, mem_values.2 ⟨r, hr, rfl⟩⟩
  have rank : Module.finrank ℝ E = Module.finrank ℝ (values rows → ℝ) := by rw [Module.finrank_fintype_fun_eq_card, Fintype.card_coe, hcard]
  exact ⟨(LinearEquiv.ofInjectiveOfFinrankEq L inj rank).toContinuousLinearEquiv, fun _ _ => rfl⟩

/-- **Theorem 6** at one shape for any linear log rates, any rows and any windows: with as many values of the covariates as numbers in `k`, a `k` is the highest point exactly if each value has its own best rate there. And a top in `k` is the highest point. -/
theorem form_groups (h : ∀ r ∈ rows, r.row.Legal) (hs : ∀ r ∈ rows, r.row.Says) (hf : FormRank rows v) (hcard : (values rows).card = Module.finrank ℝ E) {b : ℝ} (hb : 0 < b) :
    (∀ k, Highest (formLik rows v b) univ k ↔ ∀ z ∈ values rows, Highest (rateLik (groupRows rows z) b) (Ioi 0) (exp (v z k))) ∧
    ((∃ k, Highest (formLik rows v b) univ k) ↔ ∀ z ∈ values rows, b ∈ groupShapes rows z) ∧
    (∀ k, Highest (formLik rows v b) univ k → formLik rows v b k = ∑ z ∈ values rows, groupCurve rows z b) ∧ ∀ k, IsLocalMax (formLik rows v b) k → Highest (formLik rows v b) univ k := by
  obtain ⟨T, hT⟩ := form_equiv hf hcard
  have rates : ∀ k, formLik rows v b k = ratesLik rows b fun z => exp (v z k) := fun k => by
    rw [formLik_groups, ratesLik]; exact (Finset.sum_coe_sort (values rows) fun z => rateLik (groupRows rows z) b (exp (v z k))).symm
  have back : ∀ θ ∈ positive rows, (fun z : values rows => exp (v z (T.symm fun z => log (θ z)))) = θ := fun θ hθ => funext fun z => by
    rw [← hT, T.apply_symm_apply, exp_log (hθ z)]
  have key : ∀ k, Highest (formLik rows v b) univ k ↔ ∀ z ∈ values rows, Highest (rateLik (groupRows rows z) b) (Ioi 0) (exp (v z k)) := fun k => by
    have : (∀ z ∈ values rows, Highest (rateLik (groupRows rows z) b) (Ioi 0) (exp (v z k))) ↔ Highest (ratesLik rows b) (positive rows) fun z => exp (v z k) := by
      rw [rates_highest]; exact ⟨fun h z => h z z.2, fun h z hz => h ⟨z, hz⟩⟩
    rw [this]
    constructor
    · rintro ⟨-, h2⟩
      refine ⟨fun z => exp_pos _, fun θ hθ => ?_⟩
      have := h2 (T.symm fun z => log (θ z)) trivial
      rwa [rates, rates, back θ hθ] at this
    · rintro ⟨-, h2⟩
      refine ⟨trivial, fun k' _ => ?_⟩
      rw [rates, rates]; exact h2 _ fun z => exp_pos _
  refine ⟨key, ⟨fun ⟨k, hk⟩ z hz => ⟨hb, _, (key k).1 hk z hz⟩, fun hz => ?_⟩, fun k hk => ?_, fun k hk => ?_⟩
  · refine ⟨T.symm fun z => log (groupRate rows z b), (key _).2 fun z hzv => ?_⟩
    have top := highestAt_spec (hz z hzv).2
    have e := congrFun (back (fun z => groupRate rows z b) fun z => (highestAt_spec (hz z z.2).2).1) ⟨z, hzv⟩
    simp only at e; rw [e]; exact top
  · rw [formLik_groups]
    refine Finset.sum_congr rfl fun z hz => ?_
    have a := (key k).1 hk z hz
    have top := highestAt_spec (⟨_, a⟩ : ∃ t, Highest (rateLik (groupRows rows z) b) (Ioi 0) t)
    exact le_antisymm (top.2 _ a.1) (a.2 _ top.1)
  · -- each value is at a top in its own rate
    refine (key k).2 fun z hz => ⟨exp_pos _, ?_⟩
    classical
    have legal : ∀ row ∈ groupRows rows z, row.Legal := fun row hrow => by obtain ⟨r, hr, -, rfl⟩ := mem_groupRows.1 hrow; exact h r hr
    have cc : ConcaveOn ℝ (Ioi 0) (rateLik (groupRows rows z) b) := sample_concave_rate legal hb
    -- move the one rate
    set w : E := T.symm (Pi.single ⟨z, hz⟩ 1) with hw
    have vw : ∀ z' : values rows, v z' w = if z' = ⟨z, hz⟩ then 1 else 0 := fun z' => by rw [← hT, hw, T.apply_symm_apply, Pi.single_apply]
    have mv : ∀ t : ℝ, formLik rows v b (k + t • w) - formLik rows v b k = rateLik (groupRows rows z) b (exp (v z k + t)) - rateLik (groupRows rows z) b (exp (v z k)) := fun t => by
      rw [rates, rates, ratesLik, ratesLik, ← Finset.sum_sub_distrib, Finset.sum_eq_single_of_mem (⟨z, hz⟩ : values rows) (Finset.mem_univ _) fun z' _ hne => ?_]
      · have vz : v z w = 1 := by have := vw ⟨z, hz⟩; rwa [ite_eq_left rfl] at this
        simp only [map_add, map_smul, vz, smul_eq_mul, mul_one]
      · simp only [map_add, map_smul, vw, smul_eq_mul, ite_eq_right hne, mul_zero, add_zero, sub_self]
    have line : Tendsto (fun θ : ℝ => k + (log θ - v z k) • w) (𝓝 (exp (v z k))) (𝓝 k) := by
      have c : ContinuousAt (fun θ : ℝ => k + (log θ - v z k) • w) (exp (v z k)) := continuousAt_const.add (((continuousAt_log (exp_pos _).ne').sub continuousAt_const).smul continuousAt_const)
      have e : k + (log (exp (v z k)) - v z k) • w = k := by rw [log_exp, sub_self, zero_smul, add_zero]
      have := c.tendsto; rwa [e] at this
    have loc : IsLocalMaxOn (rateLik (groupRows rows z) b) (Ioi 0) (exp (v z k)) := by
      filter_upwards [(line.eventually hk).filter_mono nhdsWithin_le_nhds, self_mem_nhdsWithin] with θ h1 h2
      have := mv (log θ - v z k)
      rw [add_sub_cancel, exp_log h2] at this; linarith
    exact fun θ hθ => IsMaxOn.of_isLocalMaxOn_of_concaveOn (exp_pos _) loc cc hθ

end Surpyval.PhOneCurveForms

#print axioms Surpyval.PhOneCurveForms.form_strictConcave
#print axioms Surpyval.PhOneCurveForms.form_best_iff
#print axioms Surpyval.PhOneCurveForms.form_groups
