import SurpyvalProofs.PhOneCurveSmooth

/-!
# Covariates that name groups, and more groups than coefficients

Theorem 6 of `docs/proofs/ph_one_curve.rst` (`groups_shapes`, `groups_peaks`, `groups_slope`) and Theorem 6a (a) and (b) (`groups_ceiling`, `groups_ceiling_met`, `groups_ceiling_not_met`, `groups_one_curve`); (c) is in `PhOneCurveTwo.lean`.

A group is the rows of one value of the covariates (`groupRows rows z`), and `rateLik (groupRows rows z) b θ` the page's `ℓ_j(β, θ)`. As on the page rows that say nothing are left out.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.PhOneCurveGroups

open Surpyval.PhOneCurveRows Surpyval.PhOneCurveSlopes Surpyval.PhOneCurveSmooth

variable {p : ℕ} {rows : List (PHRow p)}

/-! ## One group -/

/-- The different values of the covariates. -/
noncomputable def values (rows : List (PHRow p)) : Finset (Fin p → ℝ) := by classical exact (rows.map PHRow.z).toFinset

lemma mem_values {z : Fin p → ℝ} : z ∈ values rows ↔ ∃ r ∈ rows, r.z = z := by classical simp [values]

/-- The curve of a group: its highest log-likelihood over the rates, and the shapes at which it has a best rate. -/
noncomputable def groupCurve (rows : List (PHRow p)) (z : Fin p → ℝ) : ℝ → ℝ := highCurve (rateLik (groupRows rows z)) (Ioi 0)
noncomputable def groupShapes (rows : List (PHRow p)) (z : Fin p → ℝ) : Set ℝ := curveSet (rateLik (groupRows rows z)) (Ioi 0) (Ioi 0)
/-- Its best rate. -/
noncomputable def groupRate (rows : List (PHRow p)) (z : Fin p → ℝ) : ℝ → ℝ := highestAt (rateLik (groupRows rows z)) (Ioi 0)

lemma linLik_groups (rows : List (PHRow p)) (b : ℝ) (k : ℝ × (Fin p → ℝ)) : linLik rows b k = ∑ z ∈ values rows, rateLik (groupRows rows z) b (exp (k.1 + k.2 ⬝ᵥ z)) := by
  obtain ⟨Z, hZ, e⟩ := rowsLik_groups rows
  have : Z = values rows := Finset.ext fun z => by rw [hZ, mem_values]
  rw [← this]; exact e b fun z => exp (k.1 + k.2 ⬝ᵥ z)

/-- In the rate a group is strictly concave at every shape, or, if all its rows are running units in windows without an end, it falls. -/
lemma group_kinds (h : ∀ r ∈ rows, r.row.Legal) (hs : ∀ r ∈ rows, r.row.Says) {z : Fin p → ℝ} (hz : z ∈ values rows) :
    (∀ b, 0 < b → StrictConcaveOn ℝ (Ioi 0) (rateLik (groupRows rows z) b)) ∨ ∀ b, 0 < b → StrictAntiOn (rateLik (groupRows rows z) b) (Ioi 0) := by
  have legal : ∀ row ∈ groupRows rows z, row.Legal ∧ row.Says := fun row hrow => by obtain ⟨r, hr, -, rfl⟩ := mem_groupRows.1 hrow; exact ⟨h r hr, hs r hr⟩
  by_cases hc : ∃ row ∈ groupRows rows z, row.Curved
  · exact Or.inl fun b hb => sample_strict_rate (fun row hr => (legal row hr).1) hc hb
  · push Not at hc
    right
    intro b hb x hx y hy hxy
    obtain ⟨r, hr, e⟩ := mem_values.1 hz
    have hrow : r.row ∈ groupRows rows z := mem_groupRows.2 ⟨r, hr, e, rfl⟩
    unfold rateLik logLik
    refine List.sum_lt_sum _ _ (fun row hrow => ?_) ⟨r.row, hrow, ?_⟩
    · obtain ⟨c, c0, -, f⟩ := row_line (legal row hrow).1 (hc row hrow) hb
      rw [f x hx, f y hy]; exact neg_le_neg (mul_le_mul_of_nonneg_left hxy.le c0)
    · obtain ⟨c, -, c0, f⟩ := row_line (legal _ hrow).1 (hc _ hrow) hb
      rw [f x hx, f y hy]; exact neg_lt_neg (mul_lt_mul_of_pos_left hxy (c0 (legal _ hrow).2))

/-- A group that falls has no best rate. -/
lemma falls_no_best {f : ℝ → ℝ} (hf : StrictAntiOn f (Ioi 0)) : ¬∃ k, Highest f (Ioi 0) k := fun ⟨k, hk, h⟩ => by
  have hk0 : 0 < k := hk
  have : k / 2 ∈ Ioi (0 : ℝ) := half_pos hk0
  exact absurd (h _ this) (not_le.2 (hf this hk (half_lt_self hk0)))

/-- So a best rate of a group is its only one. -/
lemma group_unique (h : ∀ r ∈ rows, r.row.Legal) (hs : ∀ r ∈ rows, r.row.Says) {z : Fin p → ℝ} (hz : z ∈ values rows) {b : ℝ} (hb : 0 < b) {t t' : ℝ} (ht : Highest (rateLik (groupRows rows z) b) (Ioi 0) t) (ht' : Highest (rateLik (groupRows rows z) b) (Ioi 0) t') : t' = t := by
  rcases group_kinds h hs hz with hc | hf
  · exact ht.unique (hc b hb) ht'
  · exact absurd ⟨t, ht⟩ (falls_no_best (hf b hb))

/-- The log-likelihood of a sample is analytic in the shape and the rate. -/
lemma rateLik_analytic {l : List Row} (h : ∀ row ∈ l, row.Legal) : AnalyticOnNhd ℝ (fun q : ℝ × ℝ => rateLik l q.1 q.2) (Ioi 0 ×ˢ Ioi 0) := by
  rintro q ⟨hb, ht⟩
  have ht : 0 < q.2 := ht
  have near : ∀ᶠ e : ℝ × ℝ in 𝓝 q, 0 < e.2 := continuousAt_snd.eventually (lt_mem_nhds ht)
  have lg : AnalyticAt ℝ (fun q : ℝ × ℝ => (q.1, log q.2)) q := analyticAt_fst.prod (analytic_log analyticAt_snd ht)
  induction l with
  | nil => simp only [rateLik, logLik, List.map_nil, List.sum_nil]; exact analyticAt_const
  | cons row l ih =>
    have a := (row_analytic (h row List.mem_cons_self) (e := (q.1, log q.2)) hb).comp_of_eq lg rfl
    have b := ih fun row hr => h row (List.mem_cons_of_mem _ hr)
    refine (a.add b).congr ?_
    filter_upwards [near] with e he
    show Row.inLogRate row e.1 (log e.2) + rateLik l e.1 e.2 = _
    simp only [Row.inLogRate, rateLik, logLik, List.map_cons, List.sum_cons]
    rw [exp_log he]

/-! ## The slope of a highest value -/

/-- The highest value has the slope of the function with its highest point held. -/
lemma envelope {L : ℝ × ℝ → ℝ} {b : ℝ} {t : ℝ → ℝ} (hL : ContDiffAt ℝ 1 L (b, t b)) (ht : ContinuousAt t b) (hmax : ∀ᶠ b' in 𝓝 b, L (b', t b) ≤ L (b', t b') ∧ L (b, t b') ≤ L (b, t b)) :
    HasDerivAt (fun b => L (b, t b)) (fderiv ℝ L (b, t b) (1, 0)) b := by
  have S := hL.hasStrictFDerivAt (hL.differentiableAt one_ne_zero).hasFDerivAt one_ne_zero
  set D := fderiv ℝ L (b, t b) with hD
  have o := hasStrictFDerivAt_iff_isLittleO.1 S
  rw [hasDerivAt_iff_isLittleO, Asymptotics.isLittleO_iff]
  intro c hc
  have o' := Asymptotics.isLittleO_iff.1 o hc
  have t1 : Tendsto (fun b' : ℝ => ((b', t b), (b, t b))) (𝓝 b) (𝓝 ((b, t b), (b, t b))) := by
    have : ContinuousAt (fun b' : ℝ => ((b', t b), (b, t b))) b := by fun_prop
    exact this
  have t2 : Tendsto (fun b' : ℝ => ((b', t b'), (b, t b'))) (𝓝 b) (𝓝 ((b, t b), (b, t b))) := by
    have : ContinuousAt (fun b' : ℝ => ((b', t b'), (b, t b'))) b := (continuousAt_id.prodMk ht).prodMk (continuousAt_const.prodMk ht)
    exact this
  filter_upwards [t1.eventually o', t2.eventually o', hmax] with b' a1 a2 hm
  have n : ∀ x : ℝ, ‖((b', x) : ℝ × ℝ) - (b, x)‖ = |b' - b| := fun x => by simp [Prod.norm_def]
  have e : ∀ x : ℝ, D (((b', x) : ℝ × ℝ) - (b, x)) = (b' - b) * D (1, 0) := fun x => by
    have : ((b', x) : ℝ × ℝ) - (b, x) = (b' - b) • (1, 0) := by ext <;> simp
    rw [this, map_smul, smul_eq_mul]
  simp only [n, e] at a1 a2
  rw [norm_eq_abs, abs_le] at a1 a2
  rw [norm_eq_abs, abs_le, smul_eq_mul, norm_eq_abs]
  constructor <;> linarith [a1.1, a1.2, a2.1, a2.2, hm.1, hm.2]

/-- **The curve of a group** has a slope at each shape with a best rate: that of its log-likelihood in the shape with the rate held. There are such shapes only if it does not fall, and they are an open set. -/
theorem group_slope (h : ∀ r ∈ rows, r.row.Legal) (hs : ∀ r ∈ rows, r.row.Says) {z : Fin p → ℝ} (hz : z ∈ values rows) : IsOpen (groupShapes rows z) ∧
    ∀ b ∈ groupShapes rows z, HasDerivAt (groupCurve rows z) (deriv (fun b' => rateLik (groupRows rows z) b' (groupRate rows z b)) b) b := by
  have legal : ∀ row ∈ groupRows rows z, row.Legal := fun row hrow => by obtain ⟨r, hr, -, rfl⟩ := mem_groupRows.1 hrow; exact h r hr
  have an := rateLik_analytic legal
  rcases group_kinds h hs hz with hc | hf
  · obtain ⟨o, c, -⟩ := highestAt_continuous isOpen_Ioi isOpen_Ioi an.continuousOn hc
    refine ⟨o, fun b hb => ?_⟩
    have hq : (b, groupRate rows z b) ∈ Ioi (0 : ℝ) ×ˢ Ioi (0 : ℝ) := ⟨hb.1, (highestAt_spec hb.2).1⟩
    have C1 : ContDiffAt ℝ 1 (fun q : ℝ × ℝ => rateLik (groupRows rows z) q.1 q.2) (b, groupRate rows z b) := (an _ hq).contDiffAt
    have := envelope (t := groupRate rows z) C1 (c.continuousAt (o.mem_nhds hb)) (by
      filter_upwards [o.mem_nhds hb] with b' hb'
      exact ⟨(highestAt_spec hb'.2).2 _ hq.2, (highestAt_spec hb.2).2 _ (highestAt_spec hb'.2).1⟩)
    refine (show HasDerivAt (groupCurve rows z) _ b from this).congr_deriv ?_
    have line : HasDerivAt (fun b' : ℝ => (b', groupRate rows z b)) ((1 : ℝ), (0 : ℝ)) b := (hasDerivAt_id b).prodMk (hasDerivAt_const b _)
    exact (((C1.differentiableAt one_ne_zero).hasFDerivAt.comp_hasDerivAt b line).deriv).symm
  · have : groupShapes rows z = ∅ := eq_empty_of_forall_notMem fun b hb => falls_no_best (hf b hb.1) hb.2
    rw [this]; exact ⟨isOpen_empty, fun b hb => absurd hb (notMem_empty b)⟩

/-! ## Theorem 6 -/

/-- With full rank and as many values of the covariates as coefficients, any numbers for the values are a constant and a mix of the covariates, and of one only. -/
lemma values_equiv (hf : FullRank rows) (_hs : ∀ r ∈ rows, r.row.Says) (hcard : (values rows).card = p + 1) :
    ∃ T : (ℝ × (Fin p → ℝ)) ≃L[ℝ] (values rows → ℝ), ∀ k z, T k z = k.1 + k.2 ⬝ᵥ z := by
  let L : (ℝ × (Fin p → ℝ)) →ₗ[ℝ] (values rows → ℝ) :=
    { toFun := fun k z => k.1 + k.2 ⬝ᵥ z
      map_add' := fun k k' => funext fun z => by simp only [Prod.fst_add, Prod.snd_add, add_dotProduct, Pi.add_apply]; ring
      map_smul' := fun c k => funext fun z => by simp only [Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul, Pi.smul_apply, RingHom.id_apply]; ring }
  have inj : Function.Injective L := by
    rw [injective_iff_map_eq_zero]
    intro k hk
    obtain ⟨a, b⟩ := hf k.1 k.2 fun r hr _ => congrFun hk ⟨r.z, mem_values.2 ⟨r, hr, rfl⟩⟩
    exact Prod.ext a b
  have rank : Module.finrank ℝ (ℝ × (Fin p → ℝ)) = Module.finrank ℝ (values rows → ℝ) := by
    rw [Module.finrank_prod, Module.finrank_self, Module.finrank_fintype_fun_eq_card, Module.finrank_fintype_fun_eq_card, Fintype.card_fin, Fintype.card_coe, hcard, add_comm]
  exact ⟨(LinearEquiv.ofInjectiveOfFinrankEq L inj rank).toContinuousLinearEquiv, fun _ _ => rfl⟩

/-- The log-likelihood with a rate for each group. -/
noncomputable def ratesLik (rows : List (PHRow p)) (b : ℝ) (θ : values rows → ℝ) : ℝ := ∑ z : values rows, rateLik (groupRows rows z) b (θ z)

/-- The places at which each group has a rate above 0. -/
def positive (rows : List (PHRow p)) : Set (values rows → ℝ) := {θ | ∀ z, 0 < θ z}

lemma positive_open : IsOpen (positive rows) := by
  have : positive rows = ⋂ z, (fun θ : values rows → ℝ => θ z) ⁻¹' Ioi 0 := by ext; simp [positive]
  rw [this]; exact isOpen_iInter_of_finite fun z => (continuous_apply z).isOpen_preimage _ isOpen_Ioi

lemma linLik_rates (b : ℝ) (k : ℝ × (Fin p → ℝ)) : linLik rows b k = ratesLik rows b fun z => exp (k.1 + k.2 ⬝ᵥ z) := by
  rw [linLik_groups, ratesLik]; exact (Finset.sum_coe_sort (values rows) fun z => rateLik (groupRows rows z) b (exp (k.1 + k.2 ⬝ᵥ z))).symm

/-- The best rates together are the best rate of each group. -/
lemma rates_highest {b : ℝ} {θ : values rows → ℝ} : Highest (ratesLik rows b) (positive rows) θ ↔ ∀ z : values rows, Highest (rateLik (groupRows rows z) b) (Ioi 0) (θ z) := by
  classical
  constructor
  · rintro ⟨h1, h2⟩ z
    refine ⟨h1 z, fun t ht => ?_⟩
    have := h2 (Function.update θ z t) fun z' => by
      by_cases e : z' = z
      · subst e; rw [Function.update_self]; exact ht
      · rw [Function.update_of_ne e]; exact h1 z'
    rw [ratesLik, ratesLik, ← Finset.add_sum_erase _ _ (Finset.mem_univ z), ← Finset.add_sum_erase _ (fun z : values rows => rateLik (groupRows rows z) b (θ z)) (Finset.mem_univ z), Function.update_self] at this
    have e : ∑ x ∈ Finset.univ.erase z, rateLik (groupRows rows x) b (Function.update θ z t x) = ∑ x ∈ Finset.univ.erase z, rateLik (groupRows rows x) b (θ x) :=
      Finset.sum_congr rfl fun x hx => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hx)]
    rw [e] at this; linarith
  · intro h
    exact ⟨fun z => (h z).1, fun θ' hθ' => Finset.sum_le_sum fun z _ => (h z).2 _ (hθ' z)⟩

/-- **Theorem 6** of ph_one_curve.rst, first part. The covariates have full rank and as many different values as there are coefficients, `p + 1`; any rows and any windows. There is a best scale with best coefficients at exactly those shapes at which each group has a best rate, an open set; there each group has its own best rate, and the curve is the sum of the groups' curves. -/
theorem groups_shapes (h : ∀ r ∈ rows, r.row.Legal) (hs : ∀ r ∈ rows, r.row.Says) (hf : FullRank rows) (hcard : (values rows).card = p + 1) :
    bestPHShapes rows = {b | 0 < b ∧ ∀ z ∈ values rows, b ∈ groupShapes rows z} ∧ IsOpen (bestPHShapes rows) ∧
    ∀ b ∈ bestPHShapes rows, bestPHLik rows b = ∑ z ∈ values rows, groupCurve rows z b ∧ ∀ k, Highest (linLik rows b) univ k ↔ ∀ z ∈ values rows, exp (k.1 + k.2 ⬝ᵥ z) = groupRate rows z b := by
  obtain ⟨T, hT⟩ := values_equiv hf hs hcard
  -- a highest point is one of the rates
  have key : ∀ b k, Highest (linLik rows b) univ k ↔ ∀ z ∈ values rows, Highest (rateLik (groupRows rows z) b) (Ioi 0) (exp (k.1 + k.2 ⬝ᵥ z)) := fun b k => by
    have : (∀ z ∈ values rows, Highest (rateLik (groupRows rows z) b) (Ioi 0) (exp (k.1 + k.2 ⬝ᵥ z))) ↔ Highest (ratesLik rows b) (positive rows) fun z => exp (k.1 + k.2 ⬝ᵥ z) := by
      rw [rates_highest]; exact ⟨fun h z => h z z.2, fun h z hz => h ⟨z, hz⟩⟩
    rw [this]
    constructor
    · rintro ⟨-, h2⟩
      refine ⟨fun z => exp_pos _, fun θ hθ => ?_⟩
      have := h2 (T.symm fun z => log (θ z)) trivial
      rw [linLik_rates, linLik_rates] at this
      have e : (fun z : values rows => exp ((T.symm fun z => log (θ z)).1 + (T.symm fun z => log (θ z)).2 ⬝ᵥ z)) = θ := funext fun z => by
        rw [← hT, T.apply_symm_apply, exp_log (hθ z)]
      rwa [e] at this
    · rintro ⟨-, h2⟩
      refine ⟨trivial, fun k' _ => ?_⟩
      rw [linLik_rates, linLik_rates]; exact h2 _ fun z => exp_pos _
  have set : bestPHShapes rows = {b | 0 < b ∧ ∀ z ∈ values rows, b ∈ groupShapes rows z} := by
    rw [← curveSet_linLik]
    ext b
    constructor
    · rintro ⟨hb, k, hk⟩; exact ⟨hb, fun z hz => ⟨hb, _, (key b k).1 hk z hz⟩⟩
    · rintro ⟨hb, hz⟩
      refine ⟨hb, T.symm fun z => log (groupRate rows z b), (key b _).2 fun z hzv => ?_⟩
      have := highestAt_spec (hz z hzv).2
      have e := hT (T.symm fun z => log (groupRate rows z b)) ⟨z, hzv⟩
      rw [T.apply_symm_apply] at e
      rw [← e, exp_log (show 0 < groupRate rows z b from this.1)]; exact this
  refine ⟨set, ?_, fun b hb => ?_⟩
  · rw [set]
    have : {b : ℝ | 0 < b ∧ ∀ z ∈ values rows, b ∈ groupShapes rows z} = Ioi 0 ∩ ⋂ z ∈ values rows, groupShapes rows z := by ext; simp
    rw [this]; exact isOpen_Ioi.inter (isOpen_biInter_finset fun z hz => (group_slope h hs hz).1)
  · have hb' := hb
    rw [set] at hb'
    obtain ⟨hb0, hz⟩ := hb'
    have iff : ∀ k, Highest (linLik rows b) univ k ↔ ∀ z ∈ values rows, exp (k.1 + k.2 ⬝ᵥ z) = groupRate rows z b := fun k => by
      rw [key]
      refine forall₂_congr fun z hzv => ?_
      have top := highestAt_spec (hz z hzv).2
      exact ⟨fun hk => group_unique h hs hzv hb0 top hk, fun e => by rw [e]; exact top⟩
    refine ⟨?_, iff⟩
    have hR : b ∈ curveSet (linLik rows) (Ioi 0) univ := by rw [curveSet_linLik]; exact hb
    rw [← highCurve_linLik rows hb]
    show linLik rows b (highestAt (linLik rows) univ b) = _
    rw [linLik_groups]
    exact Finset.sum_congr rfl fun z hzv => by rw [(iff _).1 (highestAt_spec hR.2) z hzv]; rfl

/-- **Theorem 6** of ph_one_curve.rst, its slope: on those shapes the slope of the curve is the sum of the slopes of the groups' curves. -/
theorem groups_slope (h : ∀ r ∈ rows, r.row.Legal) (hs : ∀ r ∈ rows, r.row.Says) (hf : FullRank rows) (hcard : (values rows).card = p + 1) {b : ℝ} (hb : b ∈ bestPHShapes rows) :
    HasDerivAt (bestPHLik rows) (∑ z ∈ values rows, deriv (groupCurve rows z) b) b := by
  obtain ⟨set, o, e⟩ := groups_shapes h hs hf hcard
  have hb' := hb; rw [set] at hb'
  have d := HasDerivAt.fun_sum (u := values rows) (A := fun z => groupCurve rows z) (A' := fun z => deriv (groupCurve rows z) b) (x := b) fun z hz => ((group_slope h hs hz).2 b (hb'.2 z hz)).differentiableAt.hasDerivAt
  exact d.congr_of_eventuallyEq (by filter_upwards [o.mem_nhds hb] with b' hb' using (e b' hb').1)

/-- The rates of the groups. -/
noncomputable def toRates (rows : List (PHRow p)) (q : ℝ × (ℝ × (Fin p → ℝ))) : ℝ × (values rows → ℝ) := (q.1, fun z => exp (q.2.1 + q.2.2 ⬝ᵥ z))
/-- The log rate and the coefficients that give them. -/
noncomputable def fromRates (T : (ℝ × (Fin p → ℝ)) ≃L[ℝ] (values rows → ℝ)) (q : ℝ × (values rows → ℝ)) : ℝ × (ℝ × (Fin p → ℝ)) := (q.1, T.symm fun z => log (q.2 z))

section
variable {T : (ℝ × (Fin p → ℝ)) ≃L[ℝ] (values rows → ℝ)} (hT : ∀ k z, T k z = k.1 + k.2 ⬝ᵥ z)
include hT

lemma from_to (q : ℝ × (ℝ × (Fin p → ℝ))) : fromRates T (toRates rows q) = q := by
  refine Prod.ext rfl ?_
  show T.symm (fun z => log (exp (q.2.1 + q.2.2 ⬝ᵥ z))) = q.2
  simp only [log_exp]
  rw [show (fun z : values rows => q.2.1 + q.2.2 ⬝ᵥ z) = T q.2 from funext fun z => (hT _ _).symm, T.symm_apply_apply]

lemma to_from (q : ℝ × (values rows → ℝ)) (hq : q ∈ Ioi (0 : ℝ) ×ˢ positive rows) : toRates rows (fromRates T q) = q := by
  refine Prod.ext rfl (funext fun z => ?_)
  show exp ((T.symm fun z => log (q.2 z)).1 + (T.symm fun z => log (q.2 z)).2 ⬝ᵥ z) = q.2 z
  rw [← hT, T.apply_symm_apply, exp_log (hq.2 z)]

lemma continuous_toRates : Continuous (toRates rows) := by
  refine continuous_fst.prodMk (continuous_pi fun z => continuous_exp.comp ?_)
  have : (fun q : ℝ × (ℝ × (Fin p → ℝ)) => q.2.1 + q.2.2 ⬝ᵥ z) = fun q => T q.2 z := funext fun q => (hT _ _).symm
  rw [this]; exact (continuous_apply z).comp (T.continuous.comp continuous_snd)

/-- A peak in the log rate and the coefficients is one in the rates of the groups. -/
lemma rates_peak {q : ℝ × (ℝ × (Fin p → ℝ))} : IsPeakOf (fun q : ℝ × (ℝ × (Fin p → ℝ)) => linLik rows q.1 q.2) (Ioi 0 ×ˢ univ) q ↔
    IsPeakOf (fun q : ℝ × (values rows → ℝ) => ratesLik rows q.1 q.2) (Ioi 0 ×ˢ positive rows) (toRates rows q) := by
  have val : ∀ q, ratesLik rows (toRates rows q).1 (toRates rows q).2 = linLik rows q.1 q.2 := fun q => (linLik_rates q.1 q.2).symm
  have mf : MapsTo (toRates rows) (Ioi 0 ×ˢ univ) (Ioi 0 ×ˢ positive rows) := fun q hq => ⟨hq.1, fun z => exp_pos _⟩
  have mg : MapsTo (fromRates T) (Ioi 0 ×ˢ positive rows) (Ioi 0 ×ˢ univ) := fun q hq => ⟨hq.1, trivial⟩
  constructor
  · intro hp
    have cg : ContinuousAt (fromRates T) (toRates rows q) := by
      have : ContinuousAt (fun q : ℝ × (values rows → ℝ) => fun z => log (q.2 z)) (toRates rows q) := by
        refine continuousAt_pi.2 fun z => ContinuousAt.log ?_ (exp_pos _).ne'
        exact ((continuous_apply z).comp continuous_snd).continuousAt
      exact continuousAt_fst.prodMk (T.symm.continuous.continuousAt.comp this)
    exact IsPeakOf.map (G := fun q : ℝ × (values rows → ℝ) => ratesLik rows q.1 q.2) hp mf mg (fun q _ => from_to hT q) (to_from hT) (fun q _ => val q) cg
  · intro hp
    have ev : ∀ q ∈ Ioi (0 : ℝ) ×ˢ positive rows, (fun q : ℝ × (ℝ × (Fin p → ℝ)) => linLik rows q.1 q.2) (fromRates T q) = (fun q : ℝ × (values rows → ℝ) => ratesLik rows q.1 q.2) q := fun q hq => by
      show linLik rows (fromRates T q).1 (fromRates T q).2 = ratesLik rows q.1 q.2
      rw [← val, to_from hT q hq]
    have := IsPeakOf.map (G := fun q : ℝ × (ℝ × (Fin p → ℝ)) => linLik rows q.1 q.2) hp mg mf (to_from hT) (fun q _ => from_to hT q) ev (continuous_toRates hT).continuousAt
    rwa [from_to hT] at this

end

/-- If one group falls with its rate there is no peak. -/
lemma falling_no_peak {z : values rows} (hf : ∀ b, 0 < b → StrictAntiOn (rateLik (groupRows rows z) b) (Ioi 0)) (q : ℝ × (values rows → ℝ)) : ¬IsPeakOf (fun q : ℝ × (values rows → ℝ) => ratesLik rows q.1 q.2) (Ioi 0 ×ˢ positive rows) q := by
  classical
  obtain ⟨b, θ⟩ := q
  rintro ⟨⟨hb, hθ⟩, h2⟩
  have cont : Tendsto (fun t : ℝ => (b, Function.update θ z t)) (𝓝 (θ z)) (𝓝 (b, θ)) := by
    have : ContinuousAt (fun t : ℝ => (b, Function.update θ z t)) (θ z) := continuousAt_const.prodMk (continuousAt_const.update z continuousAt_id)
    have e : (b, Function.update θ z (θ z)) = (b, θ) := by rw [Function.update_eq_self]
    rw [← e]; exact this
  have θ0 : 0 < θ z := hθ z
  obtain ⟨t, ⟨h3, h4⟩, h5⟩ := (((cont.eventually h2).and (lt_mem_nhds θ0)).filter_mono nhdsWithin_le_nhds |>.and (self_mem_nhdsWithin (s := Iio (θ z)))).exists
  have h5 : t < θ z := h5
  have lt := h3 ⟨hb, fun z' => by
    show 0 < Function.update θ z t z'
    by_cases e : z' = z
    · subst e; rw [Function.update_self]; exact h4
    · rw [Function.update_of_ne e]; exact hθ z'⟩ fun hcon => by
      have := congrFun (congrArg Prod.snd hcon) z
      simp only [Function.update_self] at this; linarith
  have gt := hf b hb (show t ∈ Ioi (0 : ℝ) from h4) (show θ z ∈ Ioi (0 : ℝ) from θ0) h5
  have lt : ratesLik rows b (Function.update θ z t) < ratesLik rows b θ := lt
  rw [ratesLik, ratesLik, ← Finset.add_sum_erase _ _ (Finset.mem_univ z), ← Finset.add_sum_erase _ (fun z : values rows => rateLik (groupRows rows z) b (θ z)) (Finset.mem_univ z), Function.update_self] at lt
  have e : ∑ x ∈ Finset.univ.erase z, rateLik (groupRows rows x) b (Function.update θ z t x) = ∑ x ∈ Finset.univ.erase z, rateLik (groupRows rows x) b (θ x) :=
    Finset.sum_congr rfl fun x hx => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hx)]
  rw [e] at lt; linarith

/-- The sum over the groups is strictly concave in the rates if each group is. -/
lemma rates_concave (hc : ∀ z ∈ values rows, ∀ b, 0 < b → StrictConcaveOn ℝ (Ioi 0) (rateLik (groupRows rows z) b)) (b : ℝ) (hb : b ∈ Ioi (0 : ℝ)) : StrictConcaveOn ℝ (positive rows) (ratesLik rows b) := by
  refine ⟨fun x hx y hy s t hs ht hst z => ?_, fun x hx y hy hne s t hs ht hst => ?_⟩
  · show 0 < s * x z + t * y z
    rcases hs.eq_or_lt with rfl | hs
    · have : t = 1 := by linarith
      rw [this, zero_mul, one_mul, zero_add]; exact hy z
    · exact add_pos_of_pos_of_nonneg (mul_pos hs (hx z)) (mul_nonneg ht (hy z).le)
  · obtain ⟨z, hz⟩ := Function.ne_iff.1 hne
    rw [ratesLik, ratesLik, ratesLik, Finset.smul_sum, Finset.smul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_lt_sum (fun z _ => (hc z z.2 b hb).concaveOn.2 (hx z) (hy z) hs.le ht.le hst) ⟨z, Finset.mem_univ _, (hc z z.2 b hb).2 (hx z) (hy z) hz hs ht hst⟩

lemma rates_continuous (h : ∀ r ∈ rows, r.row.Legal) : ContinuousOn (fun q : ℝ × (values rows → ℝ) => ratesLik rows q.1 q.2) (Ioi 0 ×ˢ positive rows) := by
  have legal : ∀ z, ∀ row ∈ groupRows rows z, row.Legal := fun z row hrow => by obtain ⟨r, hr, -, rfl⟩ := mem_groupRows.1 hrow; exact h r hr
  unfold ratesLik
  refine continuousOn_finsetSum _ fun z _ => ?_
  have c := (rateLik_analytic (legal z)).continuousOn
  have g : ContinuousOn (fun q : ℝ × (values rows → ℝ) => (q.1, q.2 z)) (Ioi 0 ×ˢ positive rows) := Continuous.continuousOn (continuous_fst.prodMk ((continuous_apply z).comp continuous_snd))
  have := ContinuousOn.comp (g := fun q : ℝ × ℝ => rateLik (groupRows rows z) q.1 q.2) c g fun q hq => ⟨hq.1, hq.2 z⟩
  exact this

/-- **Theorem 6** of ph_one_curve.rst, the peaks: in any windows and for any rows every peak lies on the curve on which each group has its own best rate, and the peaks are one to one with those of the curve. -/
theorem groups_peaks (h : ∀ r ∈ rows, r.row.Legal) (hs : ∀ r ∈ rows, r.row.Says) (hf : FullRank rows) (hcard : (values rows).card = p + 1) :
    (∀ {a b g}, IsPHPeak rows a b g → b ∈ bestPHShapes rows ∧ ∀ z ∈ values rows, exp (logRate a b + g ⬝ᵥ z) = groupRate rows z b) ∧
    BijOn (fun q : ℝ × ℝ × (Fin p → ℝ) => q.2.1) {q | IsPHPeak rows q.1 q.2.1 q.2.2} {b | IsPeakOf (bestPHLik rows) (bestPHShapes rows) b} := by
  obtain ⟨T, hT⟩ := values_equiv hf hs hcard
  obtain ⟨set, o, e⟩ := groups_shapes h hs hf hcard
  -- a peak in the rates
  by_cases hc : ∀ z ∈ values rows, ∀ b, 0 < b → StrictConcaveOn ℝ (Ioi 0) (rateLik (groupRows rows z) b)
  · -- the sum over the groups is strictly concave in the rates
    have conc := rates_concave hc
    have cont := rates_continuous h
    have R : curveSet (ratesLik rows) (Ioi 0) (positive rows) = bestPHShapes rows := by
      rw [set]; ext b
      constructor
      · rintro ⟨hb, θ, hθ⟩; exact ⟨hb, fun z hz => ⟨hb, _, rates_highest.1 hθ ⟨z, hz⟩⟩⟩
      · rintro ⟨hb, hz⟩; exact ⟨hb, fun z => groupRate rows z b, rates_highest.2 fun z => highestAt_spec (hz z z.2).2⟩
    have best : ∀ b ∈ bestPHShapes rows, highestAt (ratesLik rows) (positive rows) b = fun z : values rows => groupRate rows z b := fun b hb => by
      have hb1 := hb; rw [← R] at hb1
      have hb2 := hb; rw [set] at hb2
      exact (Highest.unique (conc b hb1.1) (highestAt_spec hb1.2) (rates_highest.2 fun z => highestAt_spec (hb2.2 z z.2).2)).symm
    have E : EqOn (highCurve (ratesLik rows) (positive rows)) (bestPHLik rows) (bestPHShapes rows) := fun b hb => by
      rw [(e b hb).1, highCurve, best b hb]
      exact Finset.sum_coe_sort (values rows) fun z => rateLik (groupRows rows z) b (groupRate rows z b)
    have iff : ∀ {a b g}, IsPHPeak rows a b g ↔ 0 < a ∧ b ∈ bestPHShapes rows ∧ (∀ z ∈ values rows, exp (logRate a b + g ⬝ᵥ z) = groupRate rows z b) ∧ IsPeakOf (bestPHLik rows) (bestPHShapes rows) b := fun {a b g} => by
      constructor
      · intro hp
        have ha := hp.1; have hb := hp.2.1
        have h1 := (rates_peak hT).1 ((isPHPeak_iff_logRate ha hb).1 hp)
        obtain ⟨h2, h3, h4⟩ := (isPeak_iff_highCurve isOpen_Ioi positive_open cont conc (b := b) (k := fun z : values rows => exp (logRate a b + g ⬝ᵥ z))).1 h1
        rw [R] at h2 h4
        rw [best b h2] at h3
        exact ⟨ha, h2, fun z hz => congrFun h3 ⟨z, hz⟩, isPeakOf_congr E h4⟩
      · rintro ⟨ha, h2, h3, h4⟩
        have hb : 0 < b := h2.1
        refine (isPHPeak_iff_logRate ha hb).2 ((rates_peak hT).2 ((isPeak_iff_highCurve isOpen_Ioi positive_open cont conc (b := b) (k := fun z : values rows => exp (logRate a b + g ⬝ᵥ z))).2 ⟨by rw [R]; exact h2, ?_, by rw [R]; exact isPeakOf_congr E.symm h4⟩))
        rw [best b h2]; exact funext fun z => h3 z z.2
    refine ⟨fun hp => ⟨(iff.1 hp).2.1, (iff.1 hp).2.2.1⟩, fun q hq => (iff.1 hq).2.2.2, ?_, fun b hb => ?_⟩
    · rintro ⟨a, b, g⟩ hq ⟨a', b', g'⟩ hq' (rfl : b = b')
      have h1 := iff.1 (show IsPHPeak rows a b g from hq); have h2 := iff.1 (show IsPHPeak rows a' b g' from hq')
      have : (logRate a b, g) = (logRate a' b, g') := T.injective (funext fun z => by
        rw [hT, hT]; exact exp_injective ((h1.2.2.1 z z.2).trans (h2.2.2.1 z z.2).symm))
      have hb : 0 < b := h1.2.1.1
      have ea : a = a' := by rw [← scaleAt_logRate h1.1 hb, ← scaleAt_logRate h2.1 hb, (Prod.mk.inj this).1]
      rw [ea, (Prod.mk.inj this).2]
    · have hb0 : 0 < b := hb.1.1
      set k := T.symm fun z => log (groupRate rows z b) with hk
      have hb2 := hb.1; rw [set] at hb2
      refine ⟨(scaleAt b (exp k.1), b, k.2), iff.2 ⟨scaleAt_pos (exp_pos _), hb.1, fun z hz => ?_, hb⟩, rfl⟩
      rw [logRate_scaleAt hb0]
      have := hT k ⟨z, hz⟩
      rw [hk, T.apply_symm_apply] at this
      rw [← hk] at this
      rw [← this, exp_log (show 0 < groupRate rows z b from (highestAt_spec (hb2.2 z hz).2).1)]
  · -- one group falls: there is no best rate, and no top
    push Not at hc
    obtain ⟨z, hz, b0, hb0, hc⟩ := hc
    have hfall := (group_kinds h hs hz).resolve_left fun hcon => hc (hcon b0 hb0)
    have empty : bestPHShapes rows = ∅ := by
      rw [set]; refine eq_empty_of_forall_notMem fun b hb => ?_
      exact falls_no_best (hfall b hb.1) (hb.2 z hz).2
    have none : ∀ {a b g}, ¬IsPHPeak rows a b g := fun {a b g} hp => falling_no_peak (z := ⟨z, hz⟩) hfall _ ((rates_peak hT).1 ((isPHPeak_iff_logRate hp.1 hp.2.1).1 hp))
    refine ⟨fun hp => absurd hp none, fun q hq => absurd hq none, fun q hq => absurd hq none, fun b hb => ?_⟩
    have := hb.1; rw [empty] at this; exact absurd this (notMem_empty b)

/-! ## Theorem 6a (a) and (b) -/

/-- **Theorem 6a (a)** of ph_one_curve.rst: with any number of groups the log-likelihood is at most the sum of the groups' highest values. -/
theorem groups_ceiling (h : ∀ r ∈ rows, r.row.Legal) {b : ℝ} (hb : 0 < b) (k : ℝ × (Fin p → ℝ)) : linLik rows b k ≤ ∑ z ∈ values rows, ⨆ θ : {θ : ℝ // 0 < θ}, rateLik (groupRows rows z) b θ := by
  rw [linLik_groups]
  refine Finset.sum_le_sum fun z _ => ?_
  have bdd := group_bounded (l := groupRows rows z) (fun row hrow => by obtain ⟨r, hr, -, rfl⟩ := mem_groupRows.1 hrow; exact h r hr) hb
  exact le_ciSup bdd ⟨exp (k.1 + k.2 ⬝ᵥ z), exp_pos _⟩

/-- **Theorem 6a (a)**, where the ceiling is met: if some `k` gives each group its best rate, the two are equal, and that `k` is the one highest point. -/
theorem groups_ceiling_met (h : ∀ r ∈ rows, r.row.Legal) (hs : ∀ r ∈ rows, r.row.Says) (hf : FullRank rows) {b : ℝ} (hb : 0 < b) {k : ℝ × (Fin p → ℝ)} (hk : ∀ z ∈ values rows, Highest (rateLik (groupRows rows z) b) (Ioi 0) (exp (k.1 + k.2 ⬝ᵥ z))) :
    linLik rows b k = ∑ z ∈ values rows, (⨆ θ : {θ : ℝ // 0 < θ}, rateLik (groupRows rows z) b θ) ∧ Highest (linLik rows b) univ k ∧ ∀ k', Highest (linLik rows b) univ k' → k' = k := by
  have sup : ∀ z ∈ values rows, (⨆ θ : {θ : ℝ // 0 < θ}, rateLik (groupRows rows z) b θ) = rateLik (groupRows rows z) b (exp (k.1 + k.2 ⬝ᵥ z)) := fun z hz => by
    have : Nonempty {θ : ℝ // 0 < θ} := ⟨⟨1, one_pos⟩⟩
    refine le_antisymm (ciSup_le fun θ => (hk z hz).2 θ θ.2) ?_
    exact le_ciSup (f := fun θ : {θ : ℝ // 0 < θ} => rateLik (groupRows rows z) b θ) ⟨_, by rintro _ ⟨θ, rfl⟩; exact (hk z hz).2 θ θ.2⟩ ⟨_, exp_pos _⟩
  have eq : linLik rows b k = ∑ z ∈ values rows, ⨆ θ : {θ : ℝ // 0 < θ}, rateLik (groupRows rows z) b θ := by rw [linLik_groups]; exact Finset.sum_congr rfl fun z hz => (sup z hz).symm
  have top : Highest (linLik rows b) univ k := ⟨trivial, fun k' _ => (groups_ceiling h hb k').trans_eq eq.symm⟩
  refine ⟨eq, top, fun k' hk' => ?_⟩
  -- each group is at its best rate at `k'` too
  have le := hk'.2 k trivial
  rw [linLik_groups, linLik_groups] at le
  have each : ∀ z ∈ values rows, rateLik (groupRows rows z) b (exp (k'.1 + k'.2 ⬝ᵥ z)) ≤ rateLik (groupRows rows z) b (exp (k.1 + k.2 ⬝ᵥ z)) := fun z hz => (hk z hz).2 _ (exp_pos _)
  have eqs := (Finset.sum_eq_sum_iff_of_le each).1 (le_antisymm (Finset.sum_le_sum each) le)
  have rate : ∀ z ∈ values rows, k'.1 + k'.2 ⬝ᵥ z = k.1 + k.2 ⬝ᵥ z := fun z hz =>
    exp_injective (group_unique h hs hz hb (hk z hz) ⟨exp_pos _, fun θ hθ => by rw [eqs z hz]; exact (hk z hz).2 θ hθ⟩)
  obtain ⟨a1, a2⟩ := hf (k'.1 - k.1) (k'.2 - k.2) fun r hr _ => by rw [sub_dotProduct]; linarith [rate r.z (mem_values.2 ⟨r, hr, rfl⟩)]
  exact Prod.ext (sub_eq_zero.1 a1) (sub_eq_zero.1 a2)

/-- **Theorem 6a (a)**, where it is not met: if each group has a best rate and no `k` gives them all, every `k` is below the ceiling. -/
theorem groups_ceiling_not_met (h : ∀ r ∈ rows, r.row.Legal) {b : ℝ} (hb : 0 < b) (hno : ¬∃ k : ℝ × (Fin p → ℝ), ∀ z ∈ values rows, Highest (rateLik (groupRows rows z) b) (Ioi 0) (exp (k.1 + k.2 ⬝ᵥ z))) (k : ℝ × (Fin p → ℝ)) :
    linLik rows b k < ∑ z ∈ values rows, ⨆ θ : {θ : ℝ // 0 < θ}, rateLik (groupRows rows z) b θ := by
  refine lt_of_le_of_ne (groups_ceiling h hb k) fun e => hno ⟨k, fun z hz => ⟨exp_pos _, fun θ hθ => ?_⟩⟩
  have bdd : ∀ z, BddAbove (range fun θ : {θ : ℝ // 0 < θ} => rateLik (groupRows rows z) b θ) := fun z => group_bounded (fun row hrow => by obtain ⟨r, hr, -, rfl⟩ := mem_groupRows.1 hrow; exact h r hr) hb
  rw [linLik_groups] at e
  have := (Finset.sum_eq_sum_iff_of_le fun z _ => le_ciSup (bdd z) ⟨exp (k.1 + k.2 ⬝ᵥ z), exp_pos _⟩).1 e z hz
  rw [this]; exact le_ciSup (bdd z) ⟨θ, hθ⟩

/-- **Theorem 6a (b)** of ph_one_curve.rst: on a stretch of shapes at which each group has (3) the peaks lie on one curve, for any number of groups. -/
theorem groups_one_curve (h : ∀ r ∈ rows, r.row.Legal) (hf : FullRank rows) {I : Set ℝ} (hI : IsOpen I) (h0 : I ⊆ Ioi 0) (hm : ∀ b ∈ I, SameCovariatesRule rows b) :
    BijOn Prod.fst {q | IsPeakOf (fun q : ℝ × (ℝ × (Fin p → ℝ)) => linLik rows q.1 q.2) (I ×ˢ univ) q} {b | IsPeakOf (highCurve (linLik rows) univ) (curveSet (linLik rows) I univ) b} ∧
    curveSet (linLik rows) I univ = {b | b ∈ I ∧ NotSeparatedOpen rows} := by
  have S := linLik_smooth h hf hI h0 hm
  refine ⟨peaks_bijOn_highCurve S.openI S.openJ S.two.continuousOn S.concave, ?_⟩
  ext b
  constructor
  · rintro ⟨hb, hk⟩
    exact ⟨hb, (same_covariates_best_iff h hf (h0 hb) (hm b hb)).1 (by rw [← curveSet_linLik]; exact ⟨h0 hb, hk⟩)⟩
  · rintro ⟨hb, hn⟩
    have := (same_covariates_best_iff h hf (h0 hb) (hm b hb)).2 hn
    rw [← curveSet_linLik] at this; exact ⟨hb, this.2⟩

end Surpyval.PhOneCurveGroups

#print axioms Surpyval.PhOneCurveGroups.group_slope
#print axioms Surpyval.PhOneCurveGroups.groups_shapes
#print axioms Surpyval.PhOneCurveGroups.groups_slope
#print axioms Surpyval.PhOneCurveGroups.groups_peaks
#print axioms Surpyval.PhOneCurveGroups.groups_ceiling
#print axioms Surpyval.PhOneCurveGroups.groups_ceiling_met
#print axioms Surpyval.PhOneCurveGroups.groups_ceiling_not_met
#print axioms Surpyval.PhOneCurveGroups.groups_one_curve
