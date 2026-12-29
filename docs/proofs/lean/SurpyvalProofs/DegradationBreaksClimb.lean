import SurpyvalProofs.DegradationClimb
import SurpyvalProofs.DegradationBreaksBest
import SurpyvalProofs.DegradationPositiveTwo
import SurpyvalProofs.FirstPageCeiling

/-!
# Destructive degradation: a climb converges, and the fit in hand

What stands under Theorem 11 of `degradation_joint.rst` (peaks and convergence, the fit in hand), and the convergence for a Weibull
or a LogLogistic response where Theorem 12 (b) and (c) hold. The climb is in `(a, c, b)`, as points of a plane space, within `b > 0`.
-/

open Set Filter Topology Real InnerProductSpace

namespace Surpyval.DegradationBreaksClimb

open Surpyval.GeneralBest Surpyval.GeneralLogConcave Surpyval.DegradationBreaks Surpyval.DegradationBreaksBest
open Surpyval.DegradationClimb Surpyval.DegradationPositive Surpyval.DegradationPositiveTwo Surpyval.FirstPageCeiling

variable {ι : Type*} [Fintype ι] {F g ψ : ℝ → ℝ} {φ y : ι → ℝ} {know : ι → Reading}

/-- The space of `(a, c, b)`. -/
abbrev Space := EuclideanSpace ℝ (Fin 3)

/-- The numbers of a place. -/
def nums (w : Space) : ℝ × ℝ × ℝ := (w 0, w 1, w 2)

/-- The place of three numbers. -/
noncomputable def place (θ : ℝ × ℝ × ℝ) : Space := WithLp.toLp 2 ![θ.1, θ.2.1, θ.2.2]

lemma nums_place (θ : ℝ × ℝ × ℝ) : nums (place θ) = θ := rfl

lemma place_nums (w : Space) : place (nums w) = w := by ext i; fin_cases i <;> rfl

lemma place_continuous : Continuous place := by
  refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun i => ?_)
  fin_cases i
  · exact continuous_fst
  · exact continuous_snd.fst
  · exact continuous_snd.snd

/-- The places with `b > 0`. -/
def Half : Set Space := {w | 0 < w 2}

lemma half_open : IsOpen Half := isOpen_lt continuous_const (by fun_prop)

/-- The row `(1, φ, y)`. -/
noncomputable def rowAt (φ y : ι → ℝ) (i : ι) : Space := WithLp.toLp 2 ![1, φ i, y i]

omit [Fintype ι] in
lemma row_inner (i : ι) (w : Space) : ⟪rowAt φ y i, w⟫_ℝ = along φ y (nums w) i := by
  simp only [rowAt, along, nums, PiLp.inner_apply, Fin.sum_univ_three]
  simp

/-- The slope of the log-likelihood. -/
noncomputable def lineSlope (F g ψ : ℝ → ℝ) (φ y : ι → ℝ) (know : ι → Reading) (w : Space) : Space :=
  ∑ i, (partSlope F g ψ (know i) (along φ y (nums w) i) • rowAt φ y i
    + (if know i = .exact then (w 2)⁻¹ else 0) • EuclideanSpace.single 2 1)

lemma lineSlope_is (h : LogConcaveLaw F g ψ) {w : Space} (hw : w ∈ Half) :
    HasGradientAt (fun w => lineLik F g φ y know (nums w)) (lineSlope F g ψ φ y know w) w := by
  have hw : 0 < w 2 := hw
  rw [hasGradientAt_iff_hasFDerivAt]
  have h1 : ∀ i, HasFDerivAt (fun w : Space => along φ y (nums w) i) (toDual ℝ Space (rowAt φ y i)) w := fun i => by
    have e : (fun w : Space => along φ y (nums w) i) = toDual ℝ Space (rowAt φ y i) := by
      funext v; rw [toDual_apply_apply, row_inner]
    rw [e]; exact (toDual ℝ Space (rowAt φ y i)).hasFDerivAt
  have h2 : HasFDerivAt (fun w : Space => w 2) (toDual ℝ Space (EuclideanSpace.single 2 1)) w := by
    have e : (fun w : Space => w 2) = toDual ℝ Space (EuclideanSpace.single 2 1) := by
      funext v; rw [toDual_apply_apply, EuclideanSpace.inner_single_left]; simp
    rw [e]; exact (toDual ℝ Space (EuclideanSpace.single 2 1)).hasFDerivAt
  have h3 : ∀ i, HasFDerivAt (fun w : Space => part F g (know i) (along φ y (nums w) i)
      + if know i = .exact then log (w 2) else 0)
      (partSlope F g ψ (know i) (along φ y (nums w) i) • toDual ℝ Space (rowAt φ y i)
        + (if know i = .exact then (w 2)⁻¹ else 0) • toDual ℝ Space (EuclideanSpace.single 2 1)) w := fun i => by
    refine ((part_hasDerivAt h (know i) _).comp_hasFDerivAt w (h1 i)).fun_add ?_
    split_ifs
    · exact (hasDerivAt_log hw.ne').comp_hasFDerivAt w h2
    · simpa using hasFDerivAt_const (0 : ℝ) w
  have h4 := HasFDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => h3 i
  have e : toDual ℝ Space (lineSlope F g ψ φ y know w) = ∑ i, (partSlope F g ψ (know i) (along φ y (nums w) i)
      • toDual ℝ Space (rowAt φ y i)
        + (if know i = .exact then (w 2)⁻¹ else 0) • toDual ℝ Space (EuclideanSpace.single 2 1)) := by
    simp only [lineSlope, map_sum, map_add, map_smul]
  rw [e]
  exact h4

lemma partSlope_continuous (h : LogConcaveLaw F g ψ) (hψ : Continuous ψ) (k : Reading) : Continuous (partSlope F g ψ k) := by
  have hF : Continuous F := continuous_iff_continuousAt.2 fun z => (h.density z).continuousAt
  have hg : Continuous g := continuous_iff_continuousAt.2 fun z => (h.slope z).continuousAt
  cases k with
  | exact => exact hψ
  | atLeast => exact hg.neg.div (continuous_const.sub hF) fun z => (sub_pos.2 (h.F_lt_one z)).ne'
  | atMost => exact hg.div hF fun z => (h.F_pos z).ne'

lemma lineSlope_continuousOn (h : LogConcaveLaw F g ψ) (hψ : Continuous ψ) :
    ContinuousOn (lineSlope F g ψ φ y know) Half := by
  have h1 : ∀ i, ContinuousOn (fun w : Space => partSlope F g ψ (know i) (along φ y (nums w) i) • rowAt φ y i) Half := by
    intro i
    have e1 : Continuous fun w : Space => along φ y (nums w) i := by unfold along nums; fun_prop
    have e2 : Continuous fun w : Space => partSlope F g ψ (know i) (along φ y (nums w) i) :=
      (partSlope_continuous h hψ (know i)).comp e1
    exact (e2.smul continuous_const).continuousOn
  have h2 : ∀ i, ContinuousOn (fun w : Space => (if know i = .exact then (w 2)⁻¹ else 0)
      • (EuclideanSpace.single 2 1 : Space)) Half := by
    intro i
    by_cases hk : know i = .exact
    · simp only [hk, ite_true]
      have e1 : ContinuousOn (fun w : Space => w 2) Half := by fun_prop
      have e2 : ContinuousOn (fun w : Space => (w 2)⁻¹) Half := e1.inv₀ fun w hw => (show 0 < w 2 from hw).ne'
      exact e2.smul continuousOn_const
    · simp only [hk, ite_false, zero_smul]
      exact continuousOn_const
  exact continuousOn_finsetSum _ fun i _ => (h1 i).add (h2 i)

lemma space_concave (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) :
    ConcaveOn ℝ Half fun w => lineLik F g φ y know (nums w) := by
  refine ⟨(convex_Ioi (0 : ℝ)).is_linear_preimage (f := fun w : Space => w 2) ⟨fun _ _ => rfl, fun _ _ => rfl⟩,
    fun x hx w hw α β hα hβ hαβ => ?_⟩
  exact (breaks_concave (φ := φ) (y := y) (know := know) h hs).2 (show 0 < (nums x).2.2 from hx)
    (show 0 < (nums w).2.2 from hw) hα hβ hαβ

/-- A place with a slope of 0 is highest. -/
lemma highest_of_flat (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) {w : Space} (hw : w ∈ Half)
    (h0 : lineSlope F g ψ φ y know w = 0) : Highest (lineLik F g φ y know) {θ | 0 < θ.2.2} (nums w) := by
  refine ⟨hw, fun θ hθ => ?_⟩
  have h1 := below_plane (space_concave (φ := φ) (y := y) (know := know) h hs) hw (y := place θ) hθ (lineSlope_is h hw)
  rw [h0, inner_zero_left, add_zero, nums_place] at h1
  exact h1

/-- A climb arrives at `θ` if this alone is highest, and the places as good as the start are closed and bounded. -/
lemma arrives (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hψ : Continuous ψ) {θ : ℝ × ℝ × ℝ}
    (hu : ∀ θ', Highest (lineLik F g φ y know) {θ | 0 < θ.2.2} θ' → θ' = θ) {lam Lam : ℝ} {x : ℕ → Space} (hl : 0 < lam)
    (hL : 0 ≤ Lam)
    (hx : IsClimbIn Half (fun w => -lineLik F g φ y know (nums w)) (fun w => -lineSlope F g ψ φ y know w) lam Lam x)
    (hK : IsCompact {θ : ℝ × ℝ × ℝ | 0 < θ.2.2 ∧ lineLik F g φ y know (nums (x 0)) ≤ lineLik F g φ y know θ}) :
    Tendsto x atTop (𝓝 (place θ)) := by
  refine climb_arrives_in half_open (fun w hw => ?_) (lineSlope_continuousOn h hψ).neg hl hL hx ?_ fun w hw h0 => ?_
  · have := (lineSlope_is (φ := φ) (y := y) (know := know) h hw).hasFDerivAt.fun_neg
    rw [hasGradientAt_iff_hasFDerivAt]
    show HasFDerivAt _ (toDual ℝ Space (-lineSlope F g ψ φ y know w)) w
    rw [map_neg]
    exact this
  · convert hK.image place_continuous using 1
    ext w
    constructor
    · rintro ⟨hw, hle⟩
      exact ⟨nums w, ⟨hw, neg_le_neg_iff.1 hle⟩, place_nums w⟩
    · rintro ⟨θ, ⟨hθ, hle⟩, rfl⟩
      exact ⟨hθ, neg_le_neg_iff.2 hle⟩
  · rw [← place_nums w, hu _ (highest_of_flat h hs hw (neg_eq_zero.1 h0))]

/-- **Theorem 11, convergence, with an exact row** of degradation_joint.rst. Where Theorem 11 (b) gives a best answer a climb in
`(a, c, b)` converges to it from any start with `b > 0`. -/
theorem breaks_climb_arrives (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hψ : Continuous ψ) (he : ∃ i, know i = .exact)
    (ht : ∃ i j, φ i ≠ φ j) {β₀ β₁ σ : ℝ} (hb : IsBreakBest F g φ y know β₀ β₁ σ) {lam Lam : ℝ} {x : ℕ → Space}
    (hl : 0 < lam) (hL : 0 ≤ Lam)
    (hx : IsClimbIn Half (fun w => -lineLik F g φ y know (nums w)) (fun w => -lineSlope F g ψ φ y know w) lam Lam x) :
    Tendsto x atTop (𝓝 (place (-β₀ / σ, -β₁ / σ, 1 / σ))) :=
  arrives h hs hψ (fun _ hθ' => highest_unique (breaks_strictConcave h hs he ht) hθ' ((best_iff_highest h hb.1 _ _).1 hb))
    hl hL hx (breaks_good h he ht ((breaks_best_iff h he ht).1 ⟨_, _, _, hb⟩) _)

/-- **Theorem 11, convergence, with no exact row** of degradation_joint.rst. Where Theorem 11 (c) gives a best answer a climb in
`(a, c, b)` converges to it from any start above the best with `b = 0`. -/
theorem breaks_censored_climb_arrives (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hψ : Continuous ψ)
    (hne : ∀ i, know i ≠ .exact) (hd : ∀ d : ℝ × ℝ × ℝ, (∀ i, along φ y d i = 0) → d = 0) {β₀ β₁ σ : ℝ}
    (hb : IsBreakBest F g φ y know β₀ β₁ σ) {lam Lam : ℝ} {x : ℕ → Space} (hl : 0 < lam) (hL : 0 ≤ Lam)
    (hx : IsClimbIn Half (fun w => -lineLik F g φ y know (nums w)) (fun w => -lineSlope F g ψ φ y know w) lam Lam x)
    (h0 : ∀ a c, lineLik F g φ y know (a, c, 0) < lineLik F g φ y know (nums (x 0))) :
    Tendsto x atTop (𝓝 (place (-β₀ / σ, -β₁ / σ, 1 / σ))) := by
  have hf := ((breaks_censored_best_iff (φ := φ) (y := y) h hs hne hd).1 ⟨_, _, _, hb⟩).1
  refine arrives h hs hψ (fun _ hθ' => highest_unique ((censored_strictConcave h hs hne hd).subset (subset_univ _) half_convex)
    hθ' ((best_iff_highest h hb.1 _ _).1 hb)) hl hL hx ?_
  have hK := censored_good (φ := φ) (y := y) h hne hd hf (lineLik F g φ y know (nums (x 0)))
  convert hK using 1
  ext θ
  refine ⟨fun hθ => ⟨hθ.1.le, hθ.2⟩, fun hθ => ⟨lt_of_le_of_ne hθ.1 fun hz => ?_, hθ.2⟩⟩
  have h1 := h0 θ.1 θ.2.1
  have e : (θ.1, θ.2.1, (0 : ℝ)) = θ := Prod.ext rfl (Prod.ext rfl hz)
  rw [e] at h1
  exact absurd hθ.2 (not_le.2 h1)

/-- **Theorem 11, the fit in hand** of degradation_joint.rst. Theorem P5 for a destructive test: where the slopes at some
places have 0 between them, no parameters have a higher log-likelihood than the mix of the planes that touch it there. -/
theorem breaks_ceiling (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) {J : Type*} [Fintype J] {θ : J → Space}
    (hθ : ∀ j, θ j ∈ Half) {c : J → ℝ} (hc : ∀ j, 0 ≤ c j) (hc1 : ∑ j, c j = 1)
    (h0 : ∑ j, c j • lineSlope F g ψ φ y know (θ j) = 0) (β₀ β₁ : ℝ) {σ : ℝ} (hσ : 0 < σ) :
    breakLogLik F g φ y know β₀ β₁ σ
      ≤ ∑ j, c j * (lineLik F g φ y know (nums (θ j)) - ⟪lineSlope F g ψ φ y know (θ j), θ j⟫_ℝ) := by
  rw [lineLik_eq h hσ]
  have hx : place (-β₀ / σ, -β₁ / σ, 1 / σ) ∈ Half := show 0 < 1 / σ by positivity
  have h1 := ceiling_of_slopes (ℓ := fun w => lineLik F g φ y know (nums w)) (θ := θ)
    (g := fun j => lineSlope F g ψ φ y know (θ j)) (space_concave h hs) hθ (fun j => lineSlope_is h (hθ j)) hc hc1 h0 hx
  simp only [nums_place] at h1
  exact h1

/-- The laws of Theorem 11 have a `ψ` that is continuous. -/
theorem breaks_slopes_continuous : (Continuous fun z : ℝ => 1 - exp z) ∧ (Continuous fun z : ℝ => exp (-z) - 1) ∧
    (Continuous fun z : ℝ => 1 - 2 * (1 + exp (-z))⁻¹) ∧ Continuous fun z : ℝ => -z := by
  refine ⟨by fun_prop, by fun_prop, ?_, by fun_prop⟩
  have : Continuous fun z : ℝ => (1 + exp (-z))⁻¹ := 
    (continuous_const.add (continuous_exp.comp continuous_neg)).inv₀ fun z =>
      (add_pos one_pos (exp_pos (-z))).ne'
  exact continuous_const.sub (continuous_const.mul this)

/-! ## A Weibull or a LogLogistic response at two times -/

/-- The numbers `(a, c, b)` with `a + c φ = -b log α` at the two times `S` and `R`. -/
noncomputable def lineOf (S R : ℝ) (θ : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  let p := fun s => -(θ.2.2 * log (pathOf θ s))
  (p S - (p R - p S) / (R - S) * S, (p R - p S) / (R - S), θ.2.2)

lemma lineOf_at {S R : ℝ} (hSR : S ≠ R) (θ : ℝ × ℝ × ℝ) {s : ℝ} (h : s = S ∨ s = R) :
    (lineOf S R θ).1 + (lineOf S R θ).2.1 * s = -(θ.2.2 * log (pathOf θ s)) := by
  have : R - S ≠ 0 := sub_ne_zero.2 (Ne.symm hSR)
  rcases h with rfl | rfl
  · simp only [lineOf]; ring
  · simp only [lineOf]; field_simp; ring

/-- What the readings' own logs add. -/
noncomputable def logsOf (y : ι → ℝ) (know : ι → Reading) : ℝ := ∑ i, if know i = .exact then log (y i) else 0

/-- In these numbers the log-likelihood is that of Theorem 11 for the logs of the readings. -/
lemma posLik_line (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) {S R : ℝ} (hSR : S ≠ R) (h2 : ∀ i, φ i = S ∨ φ i = R)
    {θ : ℝ × ℝ × ℝ} (hθ : θ ∈ Paths φ) :
    posLik F g φ y know θ = lineLik F g φ (fun i => log (y i)) know (lineOf S R θ) - logsOf y know := by
  unfold posLik lineLik logsOf
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [rowLik_eq h (hy i) hθ.2]
  have e : along φ (fun i => log (y i)) (lineOf S R θ) i = θ.2.2 * log (y i / pathAt φ θ i) := by
    have h3 : 0 < pathAt φ θ i := hθ.1 i
    have h4 : pathOf θ (φ i) = pathAt φ θ i := rfl
    simp only [along]
    rw [lineOf_at hSR θ (h2 i), h4, log_div (hy i).ne' h3.ne']
    simp only [lineOf]; ring
  rw [e]
  split_ifs
  · show _ = part F g (know i) _ + log θ.2.2 - log (y i)
    ring
  · ring

omit [Fintype ι] in
/-- Every place with `b > 0` is that of a path. -/
lemma lineOf_onto {S R : ℝ} (hSR : S ≠ R) (h2 : ∀ i, φ i = S ∨ φ i = R) {w : ℝ × ℝ × ℝ} (hw : 0 < w.2.2) :
    ∃ θ ∈ Paths φ, lineOf S R θ = w := by
  have hRS : R - S ≠ 0 := sub_ne_zero.2 (Ne.symm hSR)
  let α := fun s => exp (-(w.1 + w.2.1 * s) / w.2.2)
  let θ : ℝ × ℝ × ℝ := (α S - (α R - α S) / (R - S) * S, (α R - α S) / (R - S), w.2.2)
  have hS : pathOf θ S = α S := by simp only [pathOf, θ]; ring
  have hR : pathOf θ R = α R := by simp only [pathOf, θ]; field_simp; ring
  have hp : ∀ s, -(w.2.2 * log (α s)) = w.1 + w.2.1 * s := fun s => by
    simp only [α, log_exp]; field_simp
  refine ⟨θ, ⟨fun i => ?_, hw⟩, ?_⟩
  · show 0 < pathOf θ (φ i)
    rcases h2 i with e | e <;> rw [e]
    · rw [hS]; exact exp_pos _
    · rw [hR]; exact exp_pos _
  · have e1 : θ.2.2 = w.2.2 := rfl
    simp only [lineOf]
    rw [hS, hR, e1, hp, hp]
    refine Prod.ext ?_ (Prod.ext ?_ rfl)
    · simp only; field_simp; ring
    · simp only; field_simp; ring

/-- **Theorem 26, convergence** of degradation_joint.rst. With units broken at two times in all, `S` and `R`, and an exact reading
at least, a climb in the numbers of `lineOf`, in which Theorem 12 (c) is proven, converges to those of the best answer from any start,
where there is one, as where Theorem 12 (b) holds. -/
theorem positive_two_climb_arrives (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hψ : Continuous ψ) (hy : ∀ i, 0 < y i)
    (he : ∃ i, know i = .exact) {S R : ℝ} (hSR : S ≠ R) (hS : ∃ i, φ i = S) (hR : ∃ i, φ i = R)
    (h2 : ∀ i, φ i = S ∨ φ i = R) {θ : ℝ × ℝ × ℝ} (hb : Highest (posLik F g φ y know) (Paths φ) θ) {lam Lam : ℝ}
    {x : ℕ → Space} (hl : 0 < lam) (hL : 0 ≤ Lam)
    (hx : IsClimbIn Half (fun w => -lineLik F g φ (fun i => log (y i)) know (nums w))
      (fun w => -lineSlope F g ψ φ (fun i => log (y i)) know w) lam Lam x) :
    Tendsto x atTop (𝓝 (place (lineOf S R θ))) := by
  have ht : ∃ i j, φ i ≠ φ j := by
    obtain ⟨i, hi⟩ := hS
    obtain ⟨j, hj⟩ := hR
    exact ⟨i, j, by rw [hi, hj]; exact hSR⟩
  have hhigh : Highest (lineLik F g φ (fun i => log (y i)) know) {θ | 0 < θ.2.2} (lineOf S R θ) := by
    refine ⟨hb.1.2, fun w hw => ?_⟩
    obtain ⟨θ', hθ', rfl⟩ := lineOf_onto (φ := φ) hSR h2 hw
    have h1 := hb.2 θ' hθ'
    rw [posLik_line h hy hSR h2 hθ', posLik_line h hy hSR h2 hb.1] at h1
    linarith
  have hf := (breaks_best_iff (φ := φ) (y := fun i => log (y i)) h he ht).1 ((exists_best_iff h).2 ⟨_, hhigh⟩)
  exact arrives h hs hψ (fun _ hθ' => highest_unique (breaks_strictConcave h hs he ht) hθ' hhigh) hl hL hx
    (breaks_good h he ht hf _)

end Surpyval.DegradationBreaksClimb

#print axioms Surpyval.DegradationBreaksClimb.breaks_climb_arrives
#print axioms Surpyval.DegradationBreaksClimb.breaks_censored_climb_arrives
#print axioms Surpyval.DegradationBreaksClimb.breaks_ceiling
#print axioms Surpyval.DegradationBreaksClimb.positive_two_climb_arrives
