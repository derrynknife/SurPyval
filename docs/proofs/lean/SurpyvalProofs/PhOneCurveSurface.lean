import SurpyvalProofs.PhOneCurveBaseline

/-!
# The surface over the numbers of a baseline, with groups

Theorem 9 of `docs/proofs/ph_one_curve.rst` with Theorem 6 (`base_groups_surface`): the peaks of any rows in any windows, where the covariates have as many values as `k` has numbers.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.PhOneCurveSurface

open Surpyval.PhOneCurveRows Surpyval.PhOneCurveSmooth Surpyval.PhOneCurveGroups Surpyval.PhOneCurveForms Surpyval.PhOneCurveBaseline

/-! ## A change to rates -/

section
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {Z : Type*} [Fintype Z] (T : E ≃L[ℝ] (Z → ℝ))

/-- All rates above 0. -/
def orthant (Z : Type*) : Set (Z → ℝ) := {θ | ∀ z, 0 < θ z}

/-- The rates of `k`, and the `k` of the rates. -/
noncomputable def ratesOf (k : E) : Z → ℝ := fun z => exp (T k z)
noncomputable def ofRates (θ : Z → ℝ) : E := T.symm fun z => log (θ z)

lemma orthant_open : IsOpen (orthant Z) := by
  have : orthant Z = ⋂ z, (fun θ : Z → ℝ => θ z) ⁻¹' Ioi 0 := by ext; simp [orthant]
  rw [this]; exact isOpen_iInter_of_finite fun z => (continuous_apply z).isOpen_preimage _ isOpen_Ioi

omit [Fintype Z] in
lemma orthant_convex : Convex ℝ (orthant Z) := fun x hx y hy s t hs ht hst z => by
  show 0 < s * x z + t * y z
  rcases hs.eq_or_lt with rfl | hs
  · have : t = 1 := by linarith
    rw [this, zero_mul, one_mul, zero_add]; exact hy z
  · exact add_pos_of_pos_of_nonneg (mul_pos hs (hx z)) (mul_nonneg ht (hy z).le)

omit [Fintype Z] in
lemma ratesOf_mem (k : E) : ratesOf T k ∈ orthant Z := fun _ => exp_pos _

omit [Fintype Z] in
lemma of_rates (k : E) : ofRates T (ratesOf T k) = k := by
  unfold ofRates ratesOf; simp only [log_exp]; exact T.symm_apply_apply k

omit [Fintype Z] in
lemma rates_of {θ : Z → ℝ} (hθ : θ ∈ orthant Z) : ratesOf T (ofRates T θ) = θ := funext fun z => by
  unfold ofRates ratesOf; rw [T.apply_symm_apply, exp_log (hθ z)]

omit [Fintype Z] in
lemma ratesOf_continuous : Continuous (ratesOf T) := continuous_pi fun z => continuous_exp.comp ((continuous_apply z).comp T.continuous)

omit [Fintype Z] in
lemma ofRates_continuous : ContinuousOn (ofRates T) (orthant Z) := T.symm.continuous.comp_continuousOn (continuousOn_pi.2 fun z => ContinuousOn.log (continuous_apply z).continuousOn fun _ hθ => (hθ z).ne')

variable {B : Type*} [TopologicalSpace B] {I : Set B} {F : B → E → ℝ}

/-- A peak in `k` is one in the rates. -/
lemma surface_peak (q : B × E) : IsPeakOf (fun q : B × E => F q.1 q.2) (I ×ˢ univ) q ↔ IsPeakOf (fun q : B × (Z → ℝ) => F q.1 (ofRates T q.2)) (I ×ˢ orthant Z) (q.1, ratesOf T q.2) := by
  have mf : MapsTo (fun q : B × E => (q.1, ratesOf T q.2)) (I ×ˢ univ) (I ×ˢ orthant Z) := fun q hq => ⟨hq.1, ratesOf_mem T _⟩
  have mg : MapsTo (fun q : B × (Z → ℝ) => (q.1, ofRates T q.2)) (I ×ˢ orthant Z) (I ×ˢ univ) := fun q hq => ⟨hq.1, trivial⟩
  have e : ∀ q : B × E, ((fun q : B × E => (q.1, ratesOf T q.2)) q).1 = q.1 := fun _ => rfl
  constructor
  · intro hp
    have cg : ContinuousAt (fun q : B × (Z → ℝ) => (q.1, ofRates T q.2)) (q.1, ratesOf T q.2) := by
      have : ContinuousAt (ofRates T) (ratesOf T q.2) := (ofRates_continuous T).continuousAt (orthant_open.mem_nhds (ratesOf_mem T _))
      exact continuousAt_fst.prodMk (ContinuousAt.comp (x := (q.1, ratesOf T q.2)) (g := ofRates T) (f := Prod.snd) this continuousAt_snd)
    exact IsPeakOf.map (G := fun q : B × (Z → ℝ) => F q.1 (ofRates T q.2)) (f := fun q : B × E => (q.1, ratesOf T q.2)) hp mf mg (fun q _ => Prod.ext rfl (of_rates T q.2)) (fun q hq => Prod.ext rfl (rates_of T hq.2)) (fun q _ => congrArg (F q.1) (of_rates T q.2)) cg
  · intro hp
    have := IsPeakOf.map (G := fun q : B × E => F q.1 q.2) (f := fun q : B × (Z → ℝ) => (q.1, ofRates T q.2)) (g := fun q : B × E => (q.1, ratesOf T q.2)) hp mg mf (fun q hq => Prod.ext rfl (rates_of T hq.2)) (fun q _ => Prod.ext rfl (of_rates T q.2)) (fun q _ => rfl) (continuous_fst.prodMk ((ratesOf_continuous T).comp continuous_snd)).continuousAt
    simp only [of_rates] at this; exact this

omit [Fintype Z] [TopologicalSpace B] in
lemma surface_highest (ψ : B) (k : E) : Highest (F ψ) univ k ↔ Highest (fun θ => F ψ (ofRates T θ)) (orthant Z) (ratesOf T k) := by
  constructor
  · rintro ⟨-, h2⟩
    refine ⟨ratesOf_mem T k, fun θ _ => ?_⟩
    simp only [of_rates]; exact h2 _ trivial
  · rintro ⟨-, h2⟩
    refine ⟨trivial, fun k' _ => ?_⟩
    have := h2 (ratesOf T k') (ratesOf_mem T k'); simp only [of_rates] at this; exact this

/-- If the function is strictly concave in the rates, its peaks are one to one with those of its highest value. -/
theorem surface_bijOn (hI : IsOpen I) (hc : ContinuousOn (fun q : B × E => F q.1 q.2) (I ×ˢ univ)) (conc : ∀ ψ ∈ I, StrictConcaveOn ℝ (orthant Z) fun θ => F ψ (ofRates T θ)) :
    BijOn Prod.fst {q | IsPeakOf (fun q : B × E => F q.1 q.2) (I ×ˢ univ) q} {ψ | IsPeakOf (highCurve F univ) (curveSet F I univ) ψ} := by
  have contL : ContinuousOn (fun q : B × (Z → ℝ) => F q.1 (ofRates T q.2)) (I ×ˢ orthant Z) := by
    have m : ContinuousOn (fun q : B × (Z → ℝ) => (q.1, ofRates T q.2)) (I ×ˢ orthant Z) := continuousOn_fst.prodMk ((ofRates_continuous T).comp continuousOn_snd fun q hq => hq.2)
    exact ContinuousOn.comp (g := fun q : B × E => F q.1 q.2) hc m fun q hq => ⟨hq.1, trivial⟩
  set L : B → (Z → ℝ) → ℝ := fun ψ θ => F ψ (ofRates T θ) with hL
  have R : curveSet L I (orthant Z) = curveSet F I univ := by
    ext ψ
    constructor
    · rintro ⟨hψ, θ, hθ⟩; exact ⟨hψ, ofRates T θ, (surface_highest T ψ _).2 (by rw [rates_of T hθ.1]; exact hθ)⟩
    · rintro ⟨hψ, k, hk⟩; exact ⟨hψ, ratesOf T k, (surface_highest T ψ k).1 hk⟩
  have C : EqOn (highCurve L (orthant Z)) (highCurve F univ) (curveSet F I univ) := fun ψ hψ => by
    have a := highestAt_spec hψ.2
    have c := (surface_highest T ψ _).1 a
    have b := highestAt_spec (show ∃ θ, Highest (L ψ) (orthant Z) θ from ⟨_, c⟩)
    have e : F ψ (highestAt F univ ψ) = L ψ (ratesOf T (highestAt F univ ψ)) := (congrArg (F ψ) (of_rates T _)).symm
    exact (le_antisymm (c.2 _ b.1) (b.2 _ c.1)).trans e.symm
  have bij := peaks_bijOn_highCurve hI orthant_open contL conc
  rw [R] at bij
  have S : {ψ | IsPeakOf (highCurve L (orthant Z)) (curveSet F I univ) ψ} = {ψ | IsPeakOf (highCurve F univ) (curveSet F I univ) ψ} := by
    ext ψ; exact ⟨fun h => isPeakOf_congr C h, fun h => isPeakOf_congr C.symm h⟩
  rw [S] at bij
  refine ⟨fun q hq => bij.mapsTo ((surface_peak T q).1 hq), fun q hq q' hq' e => ?_, fun ψ hψ => ?_⟩
  · have := Prod.mk.inj (bij.injOn ((surface_peak T q).1 hq) ((surface_peak T q').1 hq') e)
    refine Prod.ext this.1 ?_
    rw [← of_rates T q.2, ← of_rates T q'.2, this.2]
  · obtain ⟨⟨ψ', θ⟩, hq, rfl⟩ := bij.surjOn hψ
    refine ⟨(ψ', ofRates T θ), (surface_peak T _).2 ?_, rfl⟩
    simp only
    rw [rates_of T hq.1.2]; exact hq
end

/-! ## Theorem 9 with Theorem 6 -/

variable {p : ℕ} {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {rows : List (PHRow p)} {v : (Fin p → ℝ) → E →L[ℝ] ℝ} {H h : ℝ → ℝ}

/-- A baseline does not change which rows are curved in their rate. -/
lemma base_group_kinds (hB : Baseline H h) (hr : ∀ r ∈ rows, r.row.Legal) (z : Fin p → ℝ) (hc : ∃ row ∈ groupRows rows z, row.Curved) : StrictConcaveOn ℝ (Ioi 0) (rateLik (groupRows (hazardRows H rows) z) 1) := by
  have legal : ∀ row ∈ groupRows (hazardRows H rows) z, row.Legal := fun row hrow => by
    rw [hazardRows_group] at hrow
    obtain ⟨row0, h0, rfl⟩ := List.mem_map.1 hrow
    obtain ⟨r, hrr, -, rfl⟩ := mem_groupRows.1 h0; exact (onHazard_facts hB (hr r hrr)).1
  obtain ⟨row, hrow, hcv⟩ := hc
  obtain ⟨r, hrr, e, rfl⟩ := mem_groupRows.1 hrow
  exact sample_strict_rate legal ⟨onHazard H r.row, by rw [hazardRows_group]; exact List.mem_map.2 ⟨_, hrow, rfl⟩, (onHazard_facts hB (hr r hrr)).2.2.2.2.2.2 hcv⟩ one_pos

/-- The rows of one value that are none of them curved: they say something, and there is no best rate. -/
lemma base_flat_group (hB : Baseline H h) (hr : ∀ r ∈ rows, r.row.Legal) (hsay : ∀ r ∈ rows, r.row.Says) {z : Fin p → ℝ} (hz : z ∈ values rows) (hcv : ∀ row ∈ groupRows rows z, ¬row.Curved) : ¬∃ θ, Highest (baseGroup rows H h z) (Ioi 0) θ := by
  rintro ⟨θ, hθ⟩
  have hθ := (base_highest hB hr z θ).1 hθ
  refine falls_no_best (f := rateLik (groupRows (hazardRows H rows) z) 1) (fun x hx y hy hxy => ?_) ⟨θ, hθ⟩
  obtain ⟨r, hrr, e⟩ := mem_values.1 hz
  have F : ∀ row ∈ groupRows (hazardRows H rows) z, row.Legal ∧ row.Says ∧ ¬row.Curved := fun row hrow => by
    rw [hazardRows_group] at hrow
    obtain ⟨row0, h0, rfl⟩ := List.mem_map.1 hrow
    have := hcv row0 h0
    obtain ⟨r, hrr, -, rfl⟩ := mem_groupRows.1 h0
    have F := onHazard_facts hB (hr r hrr)
    exact ⟨F.1, F.2.2.1.2 (hsay r hrr), fun hc => this (F.2.2.2.2.2.1 hc)⟩
  have hrow : onHazard H r.row ∈ groupRows (hazardRows H rows) z := by rw [hazardRows_group]; exact List.mem_map.2 ⟨_, mem_groupRows.2 ⟨r, hrr, e, rfl⟩, rfl⟩
  unfold rateLik logLik
  refine List.sum_lt_sum _ _ (fun row hrow => ?_) ⟨_, hrow, ?_⟩
  · obtain ⟨c, c0, -, f⟩ := row_line (F row hrow).1 (F row hrow).2.2 one_pos
    rw [f x hx, f y hy]; exact neg_le_neg (mul_le_mul_of_nonneg_left hxy.le c0)
  · obtain ⟨c, -, c0, f⟩ := row_line (F _ hrow).1 (F _ hrow).2.2 one_pos
    rw [f x hx, f y hy]; exact neg_lt_neg (mul_lt_mul_of_pos_left hxy (c0 (F _ hrow).2.1))

variable {B : Type*} [TopologicalSpace B] {Hs hs : B → ℝ → ℝ} {I : Set B}

/-- **Theorem 9** of ph_one_curve.rst, its last sentence, with Theorem 6: with as many values of the covariates as numbers in `k`, any rows and any windows, if the log-likelihood is continuous in `(ψ, k)` every peak has the `k` at which each value has its own best rate, and the peaks are one to one with those of the highest value `ℓ*(ψ)`. -/
theorem base_groups_surface [FiniteDimensional ℝ E] (hI : IsOpen I) (hB : ∀ ψ ∈ I, Baseline (Hs ψ) (hs ψ)) (hr : ∀ r ∈ rows, r.row.Legal) (hsay : ∀ r ∈ rows, r.row.Says) (hf : FormRank rows v) (hcard : (values rows).card = Module.finrank ℝ E)
    (hc : ContinuousOn (fun q : B × E => baseLik rows v (Hs q.1) (hs q.1) q.2) (I ×ˢ univ)) :
    (∀ {ψ k}, IsPeakOf (fun q : B × E => baseLik rows v (Hs q.1) (hs q.1) q.2) (I ×ˢ univ) (ψ, k) → ∀ z ∈ values rows, Highest (baseGroup rows (Hs ψ) (hs ψ) z) (Ioi 0) (exp (v z k))) ∧
    BijOn Prod.fst {q | IsPeakOf (fun q : B × E => baseLik rows v (Hs q.1) (hs q.1) q.2) (I ×ˢ univ) q} {ψ | IsPeakOf (highCurve (fun ψ => baseLik rows v (Hs ψ) (hs ψ)) univ) (curveSet (fun ψ => baseLik rows v (Hs ψ) (hs ψ)) I univ) ψ} := by
  set F := fun ψ => baseLik rows v (Hs ψ) (hs ψ) with hF
  have G := fun ψ hψ => base_groups (v := v) (hB ψ hψ) hr hsay hf hcard
  -- at a peak `k` is a top at its `ψ`, so the highest point
  have loc : ∀ {ψ k}, IsPeakOf (fun q : B × E => F q.1 q.2) (I ×ˢ univ) (ψ, k) → ψ ∈ I ∧ Highest (F ψ) univ k := fun {ψ k} hp => by
    refine ⟨hp.1.1, (G ψ hp.1.1).2.2.2 k ?_⟩
    have t : Tendsto (fun k : E => (ψ, k)) (𝓝 k) (𝓝 (ψ, k)) := (continuous_const.prodMk continuous_id).tendsto k
    filter_upwards [t.eventually hp.2] with k' hk'
    by_cases e : k' = k
    · rw [e]
    · exact (hk' ⟨hp.1.1, trivial⟩ fun he => e (Prod.mk.inj he).2).le
  refine ⟨fun hp => ((G _ (loc hp).1).1 _).1 (loc hp).2, ?_⟩
  by_cases hcv : ∀ z ∈ values rows, ∃ row ∈ groupRows rows z, row.Curved
  · -- in the rates of the values it is strictly concave
    obtain ⟨T, hT⟩ := form_equiv hf hcard
    refine surface_bijOn (F := F) T hI hc fun ψ hψ => ?_
    have sum : ∀ θ ∈ orthant (values rows), F ψ (ofRates T θ) = ∑ z : values rows, baseGroup rows (Hs ψ) (hs ψ) z (θ z) := fun θ hθ => by
      have e : ∀ z : values rows, exp (v z (ofRates T θ)) = θ z := fun z => by rw [← hT]; exact congrFun (rates_of T hθ) z
      refine ((G ψ hψ).2.2.1 (ofRates T θ)).trans ((Finset.sum_coe_sort (values rows) fun z => baseGroup rows (Hs ψ) (hs ψ) z (exp (v z (ofRates T θ)))).symm.trans ?_)
      exact Finset.sum_congr rfl fun z _ => by rw [e z]
    have one : ∀ z ∈ values rows, StrictConcaveOn ℝ (Ioi 0) (baseGroup rows (Hs ψ) (hs ψ) z) := fun z hz =>
      ((base_group_kinds (hB ψ hψ) hr z (hcv z hz)).add_const ((groupRows rows z).map (hazardOf (hs ψ))).sum).congr fun θ hθ => (baseGroup_eq (hB ψ hψ) hr z hθ).symm
    refine ⟨orthant_convex, fun x hx y hy hne s t hs ht hst => ?_⟩
    obtain ⟨z, hz⟩ := Function.ne_iff.1 hne
    simp only
    rw [sum x hx, sum y hy, sum _ (orthant_convex hx hy hs.le ht.le hst), Finset.smul_sum, Finset.smul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_lt_sum (fun z _ => (one z z.2).concaveOn.2 (hx z) (hy z) hs.le ht.le hst) ⟨z, Finset.mem_univ _, (one z z.2).2 (hx z) (hy z) hz hs ht hst⟩
  · -- the rows of one value only fall in its rate: no best rate, no peak
    push Not at hcv
    obtain ⟨z, hz, hcv⟩ := hcv
    have none : ∀ ψ ∈ I, ¬∃ k, Highest (F ψ) univ k := fun ψ hψ he => base_flat_group (hB ψ hψ) hr hsay hz hcv ((G ψ hψ).2.1.1 he z hz)
    have no : ∀ q, ¬IsPeakOf (fun q : B × E => F q.1 q.2) (I ×ˢ univ) q := fun ⟨ψ, k⟩ hq => none ψ (loc hq).1 ⟨k, (loc hq).2⟩
    exact ⟨fun q hq => absurd hq (no q), fun q hq => absurd hq (no q), fun ψ hψ => absurd hψ.1.2 (none ψ hψ.1.1)⟩

end Surpyval.PhOneCurveSurface

#print axioms Surpyval.PhOneCurveSurface.surface_bijOn
#print axioms Surpyval.PhOneCurveSurface.base_groups_surface
