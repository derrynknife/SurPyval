import SurpyvalProofs.TruncatedRegressionsNormal
import SurpyvalProofs.TruncatedRegressionsLogistic
import SurpyvalProofs.NormalHazard

/-!
# The normal law: a row, its ceilings, and the hazard

Of `docs/proofs/truncated_regressions.rst`: the row in the coordinates `(μ, q) = (b x'k, b²)`, the ceilings that Lemma 10 gives, and Lemmas 11 and 12.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

variable {A B : EReal} {b m : ℝ}

/-! ## The row -/

/-- The normal law, and its density. -/
noncomputable def normF (z : ℝ) : ℝ := area z / allArea
noncomputable def normDens (z : ℝ) : ℝ := bell z / allArea

/-- They are those of `GeneralLogConcave.lean`, so what is said there of a law with a log-concave density holds. -/
lemma normal_is_law : GeneralLogConcave.LogConcaveLaw normF normDens (fun z => -z) := by
  have e1 : normF = fun z => ∫ u in Iic z, exp (-u ^ 2 / 2) / √(2 * π) := by
    funext z; rw [normF, allArea_eq, integral_div]; rfl
  have e2 : normDens = fun z => exp (-z ^ 2 / 2) / √(2 * π) := by funext z; rw [normDens, allArea_eq]; rfl
  rw [e1, e2]; exact GeneralLogConcave.normal_law

/-- With `μ = b m` and `q = b²` the exponent is that of the normal density at `m + b v`, but for a number. -/
lemma bell_expo (m b v : ℝ) : bell (m + b * v) = exp (-m ^ 2 / 2) * exp (expo (b * m, b ^ 2) v) := by
  rw [bell, ← exp_add, expo]; congr 1; ring

/-- The chance between two ends. -/
lemma normal_chance (hAB : A < B) (hb : 0 < b) (m : ℝ) :
    chanceIn normF m b A B = b / allArea * exp (-m ^ 2 / 2) * whole A B (b * m, b ^ 2) := by
  have hA := allArea_pos
  have d : ∀ v : ℝ, HasDerivAt (fun v => area (m + b * v)) (b * bell (m + b * v)) v := fun v => by
    have i : HasDerivAt (fun v => m + b * v) b v := by simpa using ((hasDerivAt_id v).const_mul b).const_add m
    exact ((hasDeriv_area _).comp v i).congr_deriv (by ring)
  have int : Integrable fun v => b * bell (m + b * v) := ((integrable_bell.comp_add_left m).comp_mul_left' hb.ne').const_mul b
  have up : Tendsto (fun v : ℝ => m + b * v) atTop atTop := tendsto_atTop_add_const_left _ _ (tendsto_id.const_mul_atTop hb)
  have dn : Tendsto (fun v : ℝ => m + b * v) atBot atBot := tendsto_atBot_add_const_left _ _ (tendsto_id.const_mul_atBot hb)
  have key : failedBy normF m b B - failedBy normF m b A = (∫ v in ages A B, b * bell (m + b * v)) / allArea := by
    induction A with
    | top => exact absurd hAB (not_lt.2 le_top)
    | bot => induction B with
      | bot => exact absurd hAB (lt_irrefl _)
      | top =>
        have e : ages ⊥ ⊤ = univ := by ext v; simp [ages]
        rw [e, setIntegral_univ, integral_of_hasDerivAt_of_tendsto d int (area_atBot.comp dn) (area_atTop.comp up)]
        simp [hA.ne']
      | coe y =>
        have e : ages ⊥ y = Iio y := by ext v; simp [ages]
        rw [e, ← integral_Iic_eq_integral_Iio, integral_Iic_of_hasDerivAt_of_tendsto' (fun v _ => d v) int.integrableOn (area_atBot.comp dn)]
        simp [normF]
    | coe x => induction B with
      | bot => exact absurd hAB (not_lt.2 bot_le)
      | top =>
        have e : ages x ⊤ = Ioi x := by ext v; simp [ages]
        rw [e, integral_Ioi_of_hasDerivAt_of_tendsto' (fun v _ => d v) int.integrableOn (area_atTop.comp up)]
        simp only [failedBy_top, failedBy_coe, normF]; field_simp
      | coe y =>
        have h := EReal.coe_lt_coe_iff.1 hAB
        have e : ages x y = Ioo x y := by ext v; simp [ages]
        rw [e, ← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le h.le, intervalIntegral.integral_eq_sub_of_hasDerivAt (fun v _ => d v) int.intervalIntegrable]
        simp only [failedBy_coe, normF]; ring
  rw [chanceIn, key]
  have e : ∫ v in ages A B, b * bell (m + b * v) = b * exp (-m ^ 2 / 2) * whole A B (b * m, b ^ 2) := by
    rw [whole, ← integral_const_mul]; exact integral_congr_ae (Eventually.of_forall fun v => by simp only [bell_expo]; ring)
  rw [e]; ring

/-- What a row adds, in these coordinates: `I_se - I_lr`, or `-(q s²/2 + μ s) - I_lr` for an exact failure. -/
noncomputable def normalRow (row : LineRow) (θ : ℝ × ℝ) : ℝ :=
  (match row.seen with
    | .at s => expo θ s
    | .within s e => logWhole s e θ) - logWhole row.l row.r θ

/-- **The row** of the page, for the normal law. -/
theorem normal_row {row : LineRow} (hr : row.Legal) (hb : 0 < b) (m : ℝ) : rowTerm normF normDens row m b = normalRow row (b * m, b ^ 2) := by
  have hA := allArea_pos
  have k0 : 0 < b / allArea * exp (-m ^ 2 / 2) := by positivity
  have hq : 0 < ((b * m, b ^ 2) : ℝ × ℝ).2 := by show 0 < b ^ 2; positivity
  have lc : ∀ {A B : EReal}, A < B → log (chanceIn normF m b A B) = log (b / allArea * exp (-m ^ 2 / 2)) + logWhole A B (b * m, b ^ 2) := fun h => by
    rw [normal_chance h hb, log_mul k0.ne' (whole_there h (there_of_pos hq)).ne', logWhole]
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, h⟩ := hr
  cases seen with
  | «at» s =>
    obtain ⟨h1, h2⟩ : l < s ∧ (s : EReal) ≤ r := h
    have d : log (b * normDens (m + b * s)) = log (b / allArea * exp (-m ^ 2 / 2)) + expo (b * m, b ^ 2) s := by
      rw [normDens, bell_expo, show b * (exp (-m ^ 2 / 2) * exp (expo (b * m, b ^ 2) s) / allArea) = b / allArea * exp (-m ^ 2 / 2) * exp (expo (b * m, b ^ 2) s) by ring,
        log_mul k0.ne' (exp_pos _).ne', log_exp]
    simp only [rowTerm, normalRow]
    rw [d, lc (h1.trans_le h2)]; ring
  | within A B =>
    obtain ⟨h1, h2, h3⟩ : l ≤ A ∧ A < B ∧ B ≤ r := h
    simp only [rowTerm, normalRow]
    rw [lc h2, lc ((h1.trans_lt h2).trans_le h3)]; ring

/-! ## The ceilings that Lemma 10 gives -/

section ceilings
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {c : Cell E} {M : Set E}

/-- A function that is convex on the cell and rises along each direction by at most a slope has its values at the points and these slopes for a ceiling. -/
lemma sublinear_ceiling {g : E → ℝ} (hg : ConvexOn ℝ c.set g) {s : Fin c.K → ℝ} (hs : ∀ k, ∀ θ ∈ c.set, ∀ t : ℝ, 0 ≤ t → g (θ + t • c.D k) ≤ g θ + t * s k) :
    IsCeiling c M g (fun j => g (c.P j)) s := by
  intro w w' hw _
  have pt : ∑ j, w j • c.P j ∈ c.set := ⟨w, 0, ⟨hw.pos, fun _ => le_rfl, hw.one⟩, by simp [Cell.at]⟩
  have base : g (∑ j, w j • c.P j) ≤ ∑ j, w j * g (c.P j) := by
    simpa using hg.map_sum_le (t := Finset.univ) (fun j _ => hw.pos j) hw.one fun j _ => c.point_mem j
  have key : ∀ S : Finset (Fin c.K), ∑ j, w j • c.P j + ∑ k ∈ S, w' k • c.D k ∈ c.set ∧
      g (∑ j, w j • c.P j + ∑ k ∈ S, w' k • c.D k) ≤ ∑ j, w j * g (c.P j) + ∑ k ∈ S, w' k * s k := by
    classical
    intro S
    induction S using Finset.induction_on with
    | empty => simpa using ⟨pt, base⟩
    | insert k S hk ih =>
      have e : ∑ j, w j • c.P j + ∑ i ∈ insert k S, w' i • c.D i = ∑ j, w j • c.P j + ∑ i ∈ S, w' i • c.D i + w' k • c.D k := by
        rw [Finset.sum_insert hk]; abel
      rw [e, Finset.sum_insert hk]
      refine ⟨Cell.move_mem ih.1 k (hw.pos' k), ?_⟩
      have := hs k _ ih.1 _ (hw.pos' k)
      linarith [ih.2]
  exact (key Finset.univ).2

/-- What is true at the points of a cell, of mixes, and of moves along its directions, is true of its members. -/
lemma cell_induction {P : Set E} (hP : Convex ℝ P) (h1 : ∀ j, c.P j ∈ P) (h2 : ∀ k, ∀ θ ∈ P, ∀ t : ℝ, 0 ≤ t → θ + t • c.D k ∈ P) : c.set ⊆ P := by
  rintro _ ⟨w, w', hw, rfl⟩
  have pt : ∑ j, w j • c.P j ∈ P := hP.sum_mem (fun j _ => hw.pos j) hw.one fun j _ => h1 j
  have key : ∀ S : Finset (Fin c.K), ∑ j, w j • c.P j + ∑ k ∈ S, w' k • c.D k ∈ P := by
    classical
    intro S
    induction S using Finset.induction_on with
    | empty => simpa using pt
    | insert k S hk ih =>
      have e : ∑ j, w j • c.P j + ∑ i ∈ insert k S, w' i • c.D i = ∑ j, w j • c.P j + ∑ i ∈ S, w' i • c.D i + w' k • c.D k := by
        rw [Finset.sum_insert hk]; abel
      rw [e]; exact h2 k _ ih _ (hw.pos' k)
  exact key Finset.univ

/-- **Lemma 10** as a ceiling of a range: `I_se` at the points, where the integral is there (at `q = 0` too, if so), and along a direction `(μ, q)` the largest value of `-(q v²/2 + μ v)` on the ages. -/
theorem normal_range_ceiling (hAB : A < B) (m q : E →L[ℝ] ℝ) (hp : ∀ j, (m (c.P j), q (c.P j)) ∈ There A B) {S : Fin c.K → ℝ}
    (hS : ∀ k, IsLUB (expo (m (c.D k), q (c.D k)) '' ages A B) (S k)) :
    IsCeiling c M (fun θ => logWhole A B (m θ, q θ)) (fun j => logWhole A B (m (c.P j), q (c.P j))) S := by
  let L : E →L[ℝ] ℝ × ℝ := m.prod q
  have sub : c.set ⊆ L ⁻¹' There A B := by
    refine cell_induction ((logWhole_convex hAB).1.linear_preimage L.toLinearMap) hp fun k θ hθ t ht => ?_
    show L (θ + t • c.D k) ∈ There A B
    rw [map_add, map_smul]
    exact (there_move hθ (fun v hv => (hS k).1 ⟨v, hv, rfl⟩) ht).1
  have cv : ConvexOn ℝ c.set fun θ => logWhole A B (L θ) := ((logWhole_convex hAB).comp_linearMap L.toLinearMap).subset sub c.convex
  refine sublinear_ceiling cv fun k θ hθ t ht => ?_
  show logWhole A B (L (θ + t • c.D k)) ≤ _
  rw [map_add, map_smul]
  obtain ⟨mem, le⟩ := there_move (sub hθ) (d := L (c.D k)) (fun v hv => (hS k).1 ⟨v, hv, rfl⟩) ht
  have := log_le_log (whole_there hAB mem) le
  rw [log_mul (exp_pos _).ne' (whole_there hAB (sub hθ)).ne', log_exp] at this
  show log _ ≤ log _ + _
  linarith

/-- **Lemma 10** as a ceiling of `-I_lr`: the tangent at any `(μ0, q0)` with `q0 > 0`. -/
theorem normal_window_ceiling (hAB : A < B) (m q : E →L[ℝ] ℝ) {θ0 : ℝ × ℝ} (h0 : 0 < θ0.2) :
    IsCeiling c (Members q) (fun θ => -logWhole A B (m θ, q θ))
      (fun j => -logWhole A B θ0 + (meanV A B θ0 * (m (c.P j) - θ0.1) + meanSq A B θ0 * (q (c.P j) - θ0.2)))
      fun k => meanV A B θ0 * m (c.D k) + meanSq A B θ0 * q (c.D k) := by
  have cv : ConcaveOn ℝ {θ : ℝ × ℝ | 0 < θ.2} fun θ => -logWhole A B θ :=
    ((logWhole_convex hAB).subset (fun θ hθ => there_of_pos hθ) ((convex_Ioi (0 : ℝ)).is_linear_preimage (IsLinearMap.mk (fun _ _ => rfl) fun _ _ => rfl))).neg
  have g := (logWhole_gradient hAB h0).neg
  let L : E →L[ℝ] ℝ := meanV A B θ0 • m + meanSq A B θ0 • q
  have k := line_ceiling (c := c) (M := Members q) L (-logWhole A B θ0 - (meanV A B θ0 * θ0.1 + meanSq A B θ0 * θ0.2)) (g := fun θ => -logWhole A B (m θ, q θ)) fun θ _ hM => by
    have := concave_le_tangent cv h0 (show ((m θ, q θ) : ℝ × ℝ) ∈ {θ : ℝ × ℝ | 0 < θ.2} from hM) g
    refine this.trans (le_of_eq ?_)
    simp only [_root_.neg_apply, pair_apply, L, _root_.add_apply, _root_.smul_apply, smul_eq_mul, Prod.fst_sub, Prod.snd_sub]; ring
  intro w w' hw hM
  refine (k w w' hw hM).trans (le_of_eq ?_)
  congr 1
  exact Finset.sum_congr rfl fun j _ => by simp only [L, _root_.add_apply, _root_.smul_apply, smul_eq_mul]; ring

end ceilings

/-! ## Lemma 11 -/

/-- **Lemma 11** of truncated_regressions.rst. The hazard `h` of the standard normal is convex and rises, its slope being `h' = h (h - z)`, and `h - z h' > 0`, at most `h(0)`. -/
theorem normal_hazard (z : ℝ) :
    HasDerivAt hazN (hazN z * (hazN z - z)) z ∧ StrictMono hazN ∧ StrictConvexOn ℝ univ hazN ∧ 0 < hazN z - z * (hazN z * (hazN z - z)) ∧
      hazN z - z * (hazN z * (hazN z - z)) ≤ hazN 0 := by
  have cv : StrictConvexOn ℝ univ hazN := by
    refine StrictMonoOn.strictConvexOn_of_deriv convex_univ (fun x _ => (hasDeriv_hazN x).continuousAt.continuousWithinAt) ?_
    have : deriv hazN = fun z => hazN z * (hazN z - z) := funext fun z => (hasDeriv_hazN z).deriv
    rw [this]; exact hazN_slope_mono.strictMonoOn _
  refine ⟨hasDeriv_hazN z, hazN_mono, cv, ?_, ?_⟩
  · -- `z (h - z) < h (h - z) < 1`
    have a := hazN_slope z
    have p := hazN_pos z
    have k := lt_hazN z
    have : z * (hazN z - z) < 1 := (mul_lt_mul_of_pos_right k (sub_pos.2 k)).trans a.2
    nlinarith
  · have := (hazN_tangent 0 z).1
    linarith

end Surpyval.TruncatedRegressions

#print axioms Surpyval.TruncatedRegressions.normal_row
#print axioms Surpyval.TruncatedRegressions.normal_range_ceiling
#print axioms Surpyval.TruncatedRegressions.normal_window_ceiling
#print axioms Surpyval.TruncatedRegressions.normal_hazard
