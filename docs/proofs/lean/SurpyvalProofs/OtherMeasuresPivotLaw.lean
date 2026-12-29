import SurpyvalProofs.OtherMeasuresExact
import SurpyvalProofs.DirectSpacingsLaw

/-!
# What a pivot gives: laws without the truth, and exact intervals

`docs/proofs/other_measures.rst`, what the second halves of Theorems 27 and 32 have in common. A fit gives a place and a spread from the ages of `n` rows and a draw, that says who is taken away. If ages `u + b z` give the place
`u + b U` and the spread `b B` (`Moves`), then the ratios `spread / b` and `(place - (u + b c)) / spread` are those of a sample from `(0, 1)`, and an interval read from the `j`-th smallest of `m` simulated ones is missed
on that side with a chance of exactly `j / (m + 1)` (`spread_exact`, `place_exact`).
-/

open Set Filter Topology MeasureTheory ProbabilityTheory
open Surpyval.OtherMeasuresExact

set_option linter.unusedSectionVars false

namespace Surpyval.OtherMeasuresPivotLaw

/-! ## Independent ages with a density have a density together -/

lemma pi_ac {n : ℕ} {μ ν : Fin n → Measure ℝ} [∀ i, SigmaFinite (μ i)] [∀ i, SigmaFinite (ν i)] (h : ∀ i, μ i ≪ ν i) : Measure.pi μ ≪ Measure.pi ν := by
  induction n with
  | zero =>
    have : Measure.pi μ = Measure.pi ν := by
      rw [Measure.pi_of_empty μ isEmptyElim, Measure.pi_of_empty ν isEmptyElim]
    rw [this]
  | succ n ih =>
    have a := (measurePreserving_piFinSuccAbove μ 0).symm
    have b := (measurePreserving_piFinSuccAbove ν 0).symm
    rw [← a.map_eq, ← b.map_eq]
    exact ((h 0).prod (ih fun i => h _)).map (MeasurableEquiv.measurable _)

variable {Ω : Type*} [MeasurableSpace Ω] {Pr : Measure Ω} [IsProbabilityMeasure Pr] {n : ℕ} {V : Type*} [MeasurableSpace V]

/-- The rows of one sample: `n` ages `u + b z` with independent `z` of the law `base`, and a draw `W` made without looking at them, of the law `draw`. -/
structure Draws (base : Measure ℝ) (draw : Measure V) (Pr : Measure Ω) (Y : Ω → Fin n → ℝ) (W : Ω → V) (u b : ℝ) : Prop where
  ages : ∀ i, AEMeasurable (fun ω => Y ω i) Pr
  drawn : AEMeasurable W Pr
  units : iIndepFun (fun i ω => Y ω i) Pr
  law : ∀ i, Pr.map (fun ω => Y ω i) = base.map fun z => u + b * z
  apart : IndepFun Y W Pr
  law_draw : Pr.map W = draw

section
variable {base : Measure ℝ} {draw : Measure V} {Y : Ω → Fin n → ℝ} {W : Ω → V} {u b : ℝ}

/-- On the scale of `z` the ages of a sample from `(u, b)` are those of one from `(0, 1)`. -/
lemma Draws.standard (hb : 0 < b) (h : Draws base draw Pr Y W u b) : Draws base draw Pr (fun ω i => (Y ω i - u) / b) W 0 1 := by
  have m : Measurable fun y : ℝ => (y - u) / b := by fun_prop
  refine ⟨fun i => m.comp_aemeasurable (h.ages i), h.drawn, h.units.comp (fun _ y => (y - u) / b) fun _ => m, fun i => ?_, ?_, h.law_draw⟩
  · have e : (fun ω => (Y ω i - u) / b) = (fun y => (y - u) / b) ∘ fun ω => Y ω i := rfl
    rw [e, ← AEMeasurable.map_map_of_aemeasurable m.aemeasurable (h.ages i), h.law, Measure.map_map m (by fun_prop)]
    congr 1; funext z; simp only [Function.comp_apply]; field_simp; ring
  · exact h.apart.comp (φ := fun y i => (y i - u) / b) (ψ := id) (by fun_prop) measurable_id

lemma Draws.ages_law (h : Draws base draw Pr Y W 0 1) : AEMeasurable Y Pr ∧ Pr.map Y = Measure.pi fun _ => base := by
  refine ⟨AEMeasurable.of_eval h.ages, ?_⟩
  have := (iIndepFun_iff_map_fun_eq_pi_map h.ages).1 h.units
  simp only [h.law, zero_add, one_mul, Measure.map_id'] at this
  exact this

lemma Draws.pair (h : Draws base draw Pr Y W 0 1) : AEMeasurable (fun ω => (Y ω, W ω)) Pr ∧ Pr.map (fun ω => (Y ω, W ω)) = (Measure.pi fun _ => base).prod draw := by
  obtain ⟨m, l⟩ := h.ages_law
  exact ⟨m.prodMk h.drawn, by rw [(indepFun_iff_map_prod_eq_prod_map_map m h.drawn).1 h.apart, h.law_draw, l]⟩

end

/-! ## Statistics of the ages and the draw -/

variable [Countable V] [MeasurableSingletonClass V] {D : Set (Fin n → ℝ)}

/-- For each draw the statistic is measurable on the ages `D`, and has no value on a set of a size above 0. -/
structure Spread0 (D : Set (Fin n → ℝ)) (R : (Fin n → ℝ) → V → ℝ) : Prop where
  meas : ∀ v, Measurable (D.indicator fun z => R z v)
  null : ∀ v c, volume {z ∈ D | R z v = c} = 0

variable {base : Measure ℝ} [IsProbabilityMeasure base] {draw : Measure V}

open Classical in
/-- `m + 1` independent samples from `(0, 1)`. -/
lemma stat_exact (ac : base ≪ volume) (hD : MeasurableSet D) (full : (Measure.pi fun _ : Fin n => base) Dᶜ = 0) {R : (Fin n → ℝ) → V → ℝ} (hR : Spread0 D R) {m j : ℕ} (hj : j ≤ m + 1)
    {Z : Fin (m + 1) → Ω → Fin n → ℝ} {W : Fin (m + 1) → Ω → V} (h : ∀ i, Draws base draw Pr (Z i) (W i) 0 1) (ind : iIndepFun (fun i ω => (Z i ω, W i ω)) Pr) :
    (∀ᵐ ω ∂Pr, ∀ i, Z i ω ∈ D) ∧ Pr.real {ω | (Finset.univ.filter fun i : Fin m => R (Z i.succ ω) (W i.succ ω) ≤ R (Z 0 ω) (W 0 ω)).card < j} = j / (m + 1) := by
  have inD : ∀ᵐ ω ∂Pr, ∀ i, Z i ω ∈ D := ae_all_iff.2 fun i => by
    obtain ⟨m, l⟩ := (h i).ages_law
    rw [← l, Measure.map_apply_of_aemeasurable m hD.compl] at full
    exact (measure_eq_zero_iff_ae_notMem.1 full).mono fun ω k => not_not.1 k
  refine ⟨inD, ?_⟩
  -- the statistic, with 0 for the ages that do not come
  set R' : (Fin n → ℝ) × V → ℝ := fun q => D.indicator (fun z => R z q.2) q.1 with hR'
  have mR' : Measurable R' := measurable_from_prod_countable_left fun v => hR.meas v
  have key := exact_rank (Pr := Pr) hj (R := fun i ω => R' (Z i ω, W i ω)) (ind.comp (fun _ => R') fun _ => mR')
    (fun i => ⟨mR'.comp_aemeasurable (h i).pair.1, mR'.comp_aemeasurable (h 0).pair.1, by
      have a : ∀ i, Pr.map (fun ω => R' (Z i ω, W i ω)) = ((Measure.pi fun _ => base).prod draw).map R' := fun i => by
        rw [← (h i).pair.2, AEMeasurable.map_map_of_aemeasurable mR'.aemeasurable (h i).pair.1]; rfl
      rw [a i, a 0]⟩) fun c => by
    have sub : {ω | R' (Z 0 ω, W 0 ω) = c} ⊆ {ω | ¬∀ i, Z i ω ∈ D} ∪ ⋃ v, Z 0 ⁻¹' {z ∈ D | R z v = c} := fun ω hω => by
      by_cases k : ∀ i, Z i ω ∈ D
      · refine Or.inr (mem_iUnion.2 ⟨W 0 ω, k 0, ?_⟩)
        have : R' (Z 0 ω, W 0 ω) = c := hω
        exact (indicator_of_mem (k 0) fun z => R z (W 0 ω)).symm.trans this
      · exact Or.inl k
    refine measure_mono_null sub (measure_union_null (ae_iff.1 inD) (measure_iUnion_null fun v => ?_))
    have me : MeasurableSet {z ∈ D | R z v = c} := by
      have : {z ∈ D | R z v = c} = D ∩ (D.indicator fun z => R z v) ⁻¹' {c} := by
        ext z; simp only [mem_ofPred_eq, mem_inter_iff, mem_preimage, mem_singleton_iff]
        exact ⟨fun k => ⟨k.1, by rw [indicator_of_mem k.1]; exact k.2⟩, fun k => ⟨k.1, by have := k.2; rwa [indicator_of_mem k.1] at this⟩⟩
      rw [this]; exact hD.inter (hR.meas v (measurableSet_singleton c))
    obtain ⟨m, l⟩ := (h 0).ages_law
    rw [← Measure.map_apply_of_aemeasurable m me, l]
    exact pi_ac (fun _ => ac) (hR.null v c)
  rw [← key]
  refine measureReal_congr ?_
  filter_upwards [inD] with ω hω
  have e : ∀ i, R' (Z i ω, W i ω) = R (Z i ω) (W i ω) := fun i => by rw [hR']; exact indicator_of_mem (hω i) _
  simp only [e]

/-! ## Fits that move with the ages -/

/-- A spread that is multiplied by `b` when the ages are. -/
structure Stretches (D : Set (Fin n → ℝ)) (B : (Fin n → ℝ) → V → ℝ) : Prop where
  within : ∀ z ∈ D, ∀ b > 0, (fun i => b * z i) ∈ D
  spread : ∀ z ∈ D, ∀ v, ∀ b > 0, B (fun i => b * z i) v = b * B z v
  pos : ∀ z ∈ D, ∀ v, 0 < B z v
  meas : ∀ v, Measurable (D.indicator fun z => B z v)

/-- A fit whose place and spread go with the ages: for the ages `u + b z` they are `u + b U` and `b B`. -/
structure Moves (D : Set (Fin n → ℝ)) (U B : (Fin n → ℝ) → V → ℝ) : Prop where
  within : ∀ z ∈ D, ∀ u, ∀ b > 0, (fun i => u + b * z i) ∈ D
  place : ∀ z ∈ D, ∀ v u, ∀ b > 0, U (fun i => u + b * z i) v = u + b * U z v
  spread : ∀ z ∈ D, ∀ v u, ∀ b > 0, B (fun i => u + b * z i) v = b * B z v
  pos : ∀ z ∈ D, ∀ v, 0 < B z v
  meas_place : ∀ v, Measurable (D.indicator fun z => U z v)
  meas_spread : ∀ v, Measurable (D.indicator fun z => B z v)

omit [MeasurableSpace V] [Countable V] [MeasurableSingletonClass V] in
lemma level_meas (hD : MeasurableSet D) {R : (Fin n → ℝ) → ℝ} (h : Measurable (D.indicator R)) (c : ℝ) : MeasurableSet {z ∈ D | R z = c} := by
  have : {z ∈ D | R z = c} = D ∩ (D.indicator R) ⁻¹' {c} := by
    ext z; simp only [mem_ofPred_eq, mem_inter_iff, mem_preimage, mem_singleton_iff]
    exact ⟨fun k => ⟨k.1, by rw [indicator_of_mem k.1]; exact k.2⟩, fun k => ⟨k.1, by have := k.2; rwa [indicator_of_mem k.1] at this⟩⟩
  rw [this]; exact hD.inter (h (measurableSet_singleton c))

lemma Stretches.spread0 (hD : MeasurableSet D) {B : (Fin n → ℝ) → V → ℝ} (h : Stretches D B) : Spread0 D B := ⟨h.meas, fun v c => by
  refine null_by_stretch (level_meas hD (h.meas v) c) fun z hz s hs h1 k => h1 ?_
  have a : B (fun i => s * z i) v = c := k.2
  rw [h.spread z hz.1 v s hs, hz.2] at a
  have : 0 < c := hz.2 ▸ h.pos z hz.1 v
  exact mul_right_cancel₀ this.ne' (a.trans (one_mul c).symm)⟩

lemma Moves.stretches {U B : (Fin n → ℝ) → V → ℝ} (h : Moves D U B) : Stretches D B :=
  ⟨fun z hz b hb => by simpa using h.within z hz 0 b hb, fun z hz v b hb => by simpa using h.spread z hz v 0 b hb, h.pos, h.meas_spread⟩

lemma Moves.ratio0 (hD : MeasurableSet D) {U B : (Fin n → ℝ) → V → ℝ} (h : Moves D U B) (c : ℝ) : Spread0 D fun z v => (U z v - c) / B z v := by
  have me : ∀ v, Measurable (D.indicator fun z => (U z v - c) / B z v) := fun v => by
    have : (D.indicator fun z => (U z v - c) / B z v) = fun z => (D.indicator (fun z => U z v) z - c) / D.indicator (fun z => B z v) z := by
      funext z; by_cases k : z ∈ D
      · simp only [indicator_of_mem k]
      · simp only [indicator_of_notMem k, div_zero]
    rw [this]; exact ((h.meas_place v).sub_const c).div (h.meas_spread v)
  refine ⟨me, fun v q => null_by_shift (level_meas hD (me v) q) fun z hz s hs k => hs ?_⟩
  have e : (fun i => z i + s) = fun i => s + 1 * z i := by funext i; ring
  have a : (U (fun i => z i + s) v - c) / B (fun i => z i + s) v = q := k.2
  have b : (U z v - c) / B z v = q := hz.2
  have p := h.pos z hz.1 v
  rw [e, h.place z hz.1 v s 1 one_pos, h.spread z hz.1 v s 1 one_pos, one_mul, one_mul, ← b, div_left_inj₀ p.ne'] at a
  linarith

/-! ## The intervals -/

variable {m j : ℕ} {Y : Fin (m + 1) → Ω → Fin n → ℝ} {W : Fin (m + 1) → Ω → V} {u b : ℝ}

/-- The data on the scale of `z`, with the simulated samples. -/
lemma standards (hb : 0 < b) (h0 : Draws base draw Pr (Y 0) (W 0) u b) (h : ∀ i : Fin m, Draws base draw Pr (Y i.succ) (W i.succ) 0 1) (ind : iIndepFun (fun i ω => (Y i ω, W i ω)) Pr) :
    ∃ Z : Fin (m + 1) → Ω → Fin n → ℝ, (∀ i, Draws base draw Pr (Z i) (W i) 0 1) ∧ iIndepFun (fun i ω => (Z i ω, W i ω)) Pr ∧ (∀ i : Fin m, Z i.succ = Y i.succ) ∧ ∀ ω, Y 0 ω = fun i => u + b * Z 0 ω i := by
  refine ⟨Fin.cons (fun ω i => (Y 0 ω i - u) / b) fun i => Y i.succ, fun i => ?_, ?_, fun i => rfl, fun ω => funext fun i => ?_⟩
  · refine Fin.cases ?_ (fun i => ?_) i
    · exact h0.standard hb
    · exact h i
  · let g : Fin (m + 1) → (Fin n → ℝ) × V → (Fin n → ℝ) × V := Fin.cons (fun q => ((fun i => (q.1 i - u) / b), q.2)) fun _ => id
    have mg : ∀ i, Measurable (g i) := fun i => by
      refine Fin.cases ?_ (fun i => ?_) i
      · change Measurable fun q : (Fin n → ℝ) × V => ((fun i => (q.1 i - u) / b), q.2)
        fun_prop
      · exact measurable_id
    have := ind.comp g mg
    convert this using 1
    funext i; refine Fin.cases ?_ (fun i => ?_) i <;> rfl
  · simp only [Fin.cons_zero]; field_simp; ring

open Classical in
/-- **The interval for the spread.** Data from `(u, b)`, and `m` samples simulated from `(0, 1)` by the same plan. The ratio of the fitted spread to the true one is below the `j`-th smallest simulated spread with a chance of
exactly `j / (m + 1)`. -/
theorem spread_exact (ac : base ≪ volume) (hD : MeasurableSet D) (full : (Measure.pi fun _ : Fin n => base) Dᶜ = 0) {U B : (Fin n → ℝ) → V → ℝ} (hF : Moves D U B) (hj : j ≤ m + 1) (hb : 0 < b)
    (h0 : Draws base draw Pr (Y 0) (W 0) u b) (h : ∀ i : Fin m, Draws base draw Pr (Y i.succ) (W i.succ) 0 1) (ind : iIndepFun (fun i ω => (Y i ω, W i ω)) Pr) :
    Pr.real {ω | (Finset.univ.filter fun i : Fin m => B (Y i.succ ω) (W i.succ ω) ≤ B (Y 0 ω) (W 0 ω) / b).card < j} = j / (m + 1) := by
  obtain ⟨Z, hZ, indZ, e, e0⟩ := standards hb h0 h ind
  obtain ⟨inD, key⟩ := stat_exact ac hD full (hF.stretches.spread0 hD) hj hZ indZ
  rw [← key]
  refine measureReal_congr ?_
  filter_upwards [inD] with ω hω
  have : B (Y 0 ω) (W 0 ω) / b = B (Z 0 ω) (W 0 ω) := by rw [e0, hF.spread _ (hω 0) _ u b hb]; field_simp
  simp only [this, e]

open Classical in
/-- The same with the spread alone, for ages that are only stretched (`u = 0`). -/
theorem stretch_exact (ac : base ≪ volume) (hD : MeasurableSet D) (full : (Measure.pi fun _ : Fin n => base) Dᶜ = 0) {B : (Fin n → ℝ) → V → ℝ} (hF : Stretches D B) (hj : j ≤ m + 1) (hb : 0 < b)
    (h0 : Draws base draw Pr (Y 0) (W 0) 0 b) (h : ∀ i : Fin m, Draws base draw Pr (Y i.succ) (W i.succ) 0 1) (ind : iIndepFun (fun i ω => (Y i ω, W i ω)) Pr) :
    Pr.real {ω | (Finset.univ.filter fun i : Fin m => B (Y i.succ ω) (W i.succ ω) ≤ B (Y 0 ω) (W 0 ω) / b).card < j} = j / (m + 1) := by
  obtain ⟨Z, hZ, indZ, e, e0⟩ := standards hb h0 h ind
  obtain ⟨inD, key⟩ := stat_exact ac hD full (hF.spread0 hD) hj hZ indZ
  rw [← key]
  refine measureReal_congr ?_
  filter_upwards [inD] with ω hω
  have : B (Y 0 ω) (W 0 ω) / b = B (Z 0 ω) (W 0 ω) := by
    rw [e0]; simp only [zero_add]; rw [hF.spread _ (hω 0) _ b hb]; field_simp
  simp only [this, e]

open Classical in
/-- **The interval for the place** (`c = 0`) and for the age `u + b c`, by which a share of the units has failed that `c` alone decides. The ratio `(place - (u + b c)) / spread` of the data is below the `j`-th smallest of the simulated
`(U - c) / B` with a chance of exactly `j / (m + 1)`. -/
theorem place_exact (ac : base ≪ volume) (hD : MeasurableSet D) (full : (Measure.pi fun _ : Fin n => base) Dᶜ = 0) {U B : (Fin n → ℝ) → V → ℝ} (hF : Moves D U B) (hj : j ≤ m + 1) (hb : 0 < b) (c : ℝ)
    (h0 : Draws base draw Pr (Y 0) (W 0) u b) (h : ∀ i : Fin m, Draws base draw Pr (Y i.succ) (W i.succ) 0 1) (ind : iIndepFun (fun i ω => (Y i ω, W i ω)) Pr) :
    Pr.real {ω | (Finset.univ.filter fun i : Fin m => (U (Y i.succ ω) (W i.succ ω) - c) / B (Y i.succ ω) (W i.succ ω) ≤ (U (Y 0 ω) (W 0 ω) - (u + b * c)) / B (Y 0 ω) (W 0 ω)).card < j} = j / (m + 1) := by
  obtain ⟨Z, hZ, indZ, e, e0⟩ := standards hb h0 h ind
  obtain ⟨inD, key⟩ := stat_exact ac hD full (hF.ratio0 hD c) hj hZ indZ
  rw [← key]
  refine measureReal_congr ?_
  filter_upwards [inD] with ω hω
  have : (U (Y 0 ω) (W 0 ω) - (u + b * c)) / B (Y 0 ω) (W 0 ω) = (U (Z 0 ω) (W 0 ω) - c) / B (Z 0 ω) (W 0 ω) := by
    rw [e0, hF.place _ (hω 0) _ u b hb, hF.spread _ (hω 0) _ u b hb, show u + b * U (Z 0 ω) (W 0 ω) - (u + b * c) = b * (U (Z 0 ω) (W 0 ω) - c) by ring, mul_div_mul_left _ _ hb.ne']
  simp only [this, e]

/-- "From the pivot to the bounds" on the page: for the chance of failure by an age, whose simulated values are `U - v B`, as many are at most `c` as there are simulated third ratios of at most `v`. -/
theorem chance_from_ratio {U B v c : ℝ} (hB : 0 < B) : U - v * B ≤ c ↔ (U - c) / B ≤ v := by
  rw [div_le_iff₀ hB]; constructor <;> intro h <;> linarith

/-! ## The laws of the ratios -/

omit [IsProbabilityMeasure Pr] [Countable V] [MeasurableSingletonClass V] in
/-- **The laws do not depend on the truth.** The data of a sample from `(u, b)` are `u + b z`, with `z` a sample from `(0, 1)`, and the three ratios of the page are those of `z`. -/
theorem ratios_of_standard [IsProbabilityMeasure Pr] {U B : (Fin n → ℝ) → V → ℝ} (hF : Moves D U B) (hb : 0 < b) {Y : Ω → Fin n → ℝ} {W : Ω → V} (h : Draws base draw Pr Y W u b) :
    ∃ Z : Ω → Fin n → ℝ, Draws base draw Pr Z W 0 1 ∧ ∀ ω, Z ω ∈ D → B (Y ω) (W ω) / b = B (Z ω) (W ω) ∧ (U (Y ω) (W ω) - u) / B (Y ω) (W ω) = U (Z ω) (W ω) / B (Z ω) (W ω) ∧
      ∀ c, (U (Y ω) (W ω) - (u + b * c)) / B (Y ω) (W ω) = (U (Z ω) (W ω) - c) / B (Z ω) (W ω) := by
  refine ⟨_, h.standard hb, fun ω hω => ?_⟩
  have e0 : Y ω = fun i => u + b * ((Y ω i - u) / b) := funext fun i => by field_simp; ring
  have p := hF.place _ hω (W ω) u b hb
  have s := hF.spread _ hω (W ω) u b hb
  rw [← e0] at p s
  have third : ∀ c, (U (Y ω) (W ω) - (u + b * c)) / B (Y ω) (W ω) = (U (fun i => (Y ω i - u) / b) (W ω) - c) / B (fun i => (Y ω i - u) / b) (W ω) := fun c => by
    rw [p, s, show ∀ q, u + b * q - (u + b * c) = b * (q - c) from fun q => by ring, mul_div_mul_left _ _ hb.ne']
  exact ⟨by rw [s]; field_simp, by simpa using third 0, third⟩

end Surpyval.OtherMeasuresPivotLaw

#print axioms Surpyval.OtherMeasuresPivotLaw.spread_exact
#print axioms Surpyval.OtherMeasuresPivotLaw.stretch_exact
#print axioms Surpyval.OtherMeasuresPivotLaw.place_exact
#print axioms Surpyval.OtherMeasuresPivotLaw.ratios_of_standard
#print axioms Surpyval.OtherMeasuresPivotLaw.chance_from_ratio
