import SurpyvalProofs.RegressionsClimb

/-!
# A climb of a regression's likelihood

Theorem 4 of `docs/proofs/regressions.rst`, and the last sentence of its Theorem 6: `RegressionsClimb.lean` for the likelihood of `RegressionsLine.lean`. `line_climb` is for data as in Theorem 1, `looked_climb` as in Theorem 3, and `held_climb` for a known spread. Each has its version in other parameters.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsClimbs

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsLine Surpyval.RegressionsBest Surpyval.RegressionsLooked Surpyval.RegressionsClimb

variable {ι : Type*} [Fintype ι] {p : ℕ} {D : ι → SeenRow p} {L : Law}

/-! ## The slope of the likelihood -/

/-- The slope of what a row adds, a vector. -/
noncomputable def rowGrad (L : Law) (row : SeenRow p) (θ : Fin (p + 2) → ℝ) : Fin (p + 2) → ℝ :=
  match row.seen with
  | .failedAt x => (θ 0)⁻¹ • Pi.single 0 1 + L.h' (odds θ x row.z) • oddsVec x row.z
  | .running x => (-(L.f (odds θ x row.z)) / (1 - L.F (odds θ x row.z))) • oddsVec x row.z
  | .failedBy x => (L.f (odds θ x row.z) / L.F (odds θ x row.z)) • oddsVec x row.z
  | .failedBetween x y => (L.F (odds θ y row.z) - L.F (odds θ x row.z))⁻¹ • (L.f (odds θ y row.z) • oddsVec y row.z - L.f (odds θ x row.z) • oddsVec x row.z)

/-- The slope `∇ℓ` of the log-likelihood. -/
noncomputable def likGrad (L : Law) (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : Fin (p + 2) → ℝ := ∑ i, (D i).n • rowGrad L (D i) θ

lemma hasFDeriv_odds (x : ℝ) (z : Fin p → ℝ) (θ : Fin (p + 2) → ℝ) : HasFDerivAt (fun θ => odds θ x z) (dotMap (oddsVec x z)) θ := by
  have e : (fun θ => odds θ x z) = dotMap (oddsVec x z) := by funext θ; rw [dotMap_apply, oddsVec_dot]
  rw [e]; exact (dotMap _).hasFDerivAt

lemma hasFDeriv_row {row : SeenRow p} (hr : row.Legal) {θ : Fin (p + 2) → ℝ} (h0 : row.Ended → 0 < θ 0) : HasFDerivAt (rowVal L row) (dotMap (rowGrad L row θ)) θ := by
  obtain ⟨seen, n, z⟩ := row
  have o := fun x => hasFDeriv_odds x z θ
  have dF : ∀ x, HasFDerivAt (fun θ => L.F (odds θ x z)) (L.f (odds θ x z) • dotMap (oddsVec x z)) θ := fun x => (L.slope_F _).comp_hasFDerivAt θ (o x)
  cases seen with
  | failedAt x =>
    have p0 : 0 < θ 0 := h0 trivial
    have d0 : HasFDerivAt (fun θ : Fin (p + 2) → ℝ => θ 0) (dotMap (Pi.single 0 1)) θ := by
      have e : (fun θ : Fin (p + 2) → ℝ => θ 0) = dotMap (Pi.single 0 1) := by funext θ; simp
      rw [e]; exact (dotMap _).hasFDerivAt
    refine ((d0.log p0.ne').add ((L.slope_h _).comp_hasFDerivAt θ (o x))).congr_fderiv ?_
    ext v; simp [rowGrad, add_dotProduct, smul_dotProduct]
  | running x =>
    have q : 0 < 1 - L.F (odds θ x z) := by linarith [L.F_lt_one (odds θ x z)]
    refine (((dF x).const_sub 1).log q.ne').congr_fderiv ?_
    ext v; simp [rowGrad, smul_dotProduct]; ring
  | failedBy x =>
    refine ((dF x).log (L.F_pos _).ne').congr_fderiv ?_
    ext v; simp [rowGrad, smul_dotProduct]; ring
  | failedBetween x y =>
    have p0 := mul_pos (h0 trivial) (sub_pos.2 hr.2 : 0 < y - x)
    rw [← odds_gap θ x y z] at p0
    refine (((dF y).sub (dF x)).log (sub_pos.2 (L.F_strictMono (sub_pos.1 p0))).ne').congr_fderiv ?_
    ext v; simp [rowGrad, smul_dotProduct, sub_dotProduct]

/-- It is the slope. -/
theorem hasFDeriv_lik (hD : ∀ i, (D i).Legal) {θ : Fin (p + 2) → ℝ} (h0 : θ ∈ Dom D) : HasFDerivAt (lik L D) (dotMap (likGrad L D θ)) θ := by
  have := HasFDerivAt.fun_sum (u := Finset.univ) fun i _ => (hasFDeriv_row (L := L) (hD i) fun h => h0 ⟨i, h⟩).const_mul (D i).n
  refine this.congr_fderiv ?_
  ext v; simp [likGrad, sum_dotProduct, smul_dotProduct]

lemma continuousAt_rowGrad {row : SeenRow p} (hr : row.Legal) {θ : Fin (p + 2) → ℝ} (h0 : row.Ended → 0 < θ 0) : ContinuousAt (rowGrad L row) θ := by
  obtain ⟨seen, n, z⟩ := row
  have cF : ∀ x, ContinuousAt (fun θ : Fin (p + 2) → ℝ => L.F (odds θ x z)) θ := fun x => (L.continuous_F.comp (continuous_odds x z)).continuousAt
  have cf : ∀ x, ContinuousAt (fun θ : Fin (p + 2) → ℝ => L.f (odds θ x z)) θ := fun x => (L.continuous_f.comp (continuous_odds x z)).continuousAt
  have ch : ∀ x, ContinuousAt (fun θ : Fin (p + 2) → ℝ => L.h' (odds θ x z)) θ := fun x => (L.smooth.comp (continuous_odds x z)).continuousAt
  cases seen with
  | failedAt x =>
    have p0 : 0 < θ 0 := h0 trivial
    have c0 : ContinuousAt (fun θ : Fin (p + 2) → ℝ => (θ 0)⁻¹) θ := (continuous_apply (0 : Fin (p + 2))).continuousAt.inv₀ p0.ne'
    exact (c0.smul continuousAt_const).add ((ch x).smul continuousAt_const)
  | running x =>
    have q : 1 - L.F (odds θ x z) ≠ 0 := by have := L.F_lt_one (odds θ x z); linarith
    have c0 : ContinuousAt (fun θ : Fin (p + 2) → ℝ => 1 - L.F (odds θ x z)) θ := continuousAt_const.sub (cF x)
    exact ((cf x).neg.div c0 q).smul continuousAt_const
  | failedBy x => exact ((cf x).div (cF x) (L.F_pos _).ne').smul continuousAt_const
  | failedBetween x y =>
    have p0 := mul_pos (h0 trivial) (sub_pos.2 hr.2 : 0 < y - x)
    rw [← odds_gap θ x y z] at p0
    have q := (sub_pos.2 (L.F_strictMono (sub_pos.1 p0))).ne'
    exact (((cF y).sub (cF x)).inv₀ q).smul (((cf y).smul continuousAt_const).sub ((cf x).smul continuousAt_const))

lemma continuousOn_likGrad (hD : ∀ i, (D i).Legal) {U : Set (Fin (p + 2) → ℝ)} (hU : U ⊆ Dom D) : ContinuousOn (likGrad L D) U := fun θ hθ => by
  have : ContinuousAt (likGrad L D) θ := tendsto_finsetSum _ fun i _ => Tendsto.const_smul (continuousAt_rowGrad (hD i) fun h => hU hθ ⟨i, h⟩) (D i).n
  exact this.continuousWithinAt

lemma right_open : IsOpen {θ : Fin (p + 2) → ℝ | 0 < θ 0} := isOpen_lt continuous_const (continuous_apply 0)

/-- Where the slope is 0 there is the best answer. -/
lemma flat_is_best (hD : ∀ i, (D i).Legal) (hno : ¬ ∃ h, WayOut D h) {θs : Fin (p + 2) → ℝ} (hs : IsLineBest L D θs) {θ : Fin (p + 2) → ℝ} (h0 : 0 < θ 0) (hg : likGrad L D θ = 0) : θ = θs := by
  by_contra hne
  refine absurd (line_flat_best (L := L) hD hno h0 (fun h => ?_) hs.1 (Ne.symm hne)) (not_lt.2 (hs.2 θ h0))
  have a := hasFDeriv_lik (L := L) hD (right_subset (D := D) h0)
  have h1 : HasDerivAt (fun t : ℝ => θ + t • h) h 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const h).const_add θ
  have a' : HasFDerivAt (lik L D) (dotMap (likGrad L D θ)) (θ + (0 : ℝ) • h) := by simpa using a
  have := a'.comp_hasDerivAt (0 : ℝ) h1
  rw [hg, dotMap_apply, zero_dotProduct] at this; exact this

/-! ## The climbs -/

/-- **Theorem 4** of regressions.rst for data as in Theorem 1: with no way out a climb gets to the highest point from any start with `b > 0`. -/
theorem line_climb (hD : ∀ i, (D i).Legal) (hE : ∃ i, (D i).Ended) (hno : ¬ ∃ h, WayOut D h) {θs : Fin (p + 2) → ℝ} (hs : IsLineBest L D θs) {lo hi : ℝ} (hlo : 0 < lo) {x : ℕ → Fin (p + 2) → ℝ} (h0 : 0 < x 0 0)
    (hc : IsClimb (lik L D) (likGrad L D) {θ | 0 < θ 0} lo hi x) : Tendsto x atTop (𝓝 θs) :=
  regression_climb_converges right_open (fun _ h => hasFDeriv_lik hD (right_subset h)) (continuousOn_likGrad hD right_subset) hlo h0 (regression_level_compact hD hE hno _) (fun _ h1 _ h2 => flat_is_best hD hno hs h1 h2) hc

/-- For data as in Theorem 3, the places with `b > 0` as good as a start above the best flat law are a closed and bounded set. -/
lemma above_flat_compact (hD : ∀ i, (D i).Legal) (hE : AllLooked D) (hno : ¬ ∃ h, WayOut D h) {θf : Fin (p + 2) → ℝ} (hf : IsFlatBest L D θf) {K : ℝ} (hK : lik L D θf < K) : IsCompact {θ | θ ∈ {θ : Fin (p + 2) → ℝ | 0 < θ 0} ∧ K ≤ lik L D θ} := by
  have e : {θ | θ ∈ {θ : Fin (p + 2) → ℝ | 0 < θ 0} ∧ K ≤ lik L D θ} = {θ | 0 ≤ θ 0 ∧ K ≤ lik L D θ} := by
    ext θ
    refine and_congr_left fun h => ⟨fun h1 => le_of_lt h1, fun h1 => lt_of_le_of_ne h1 fun h2 => ?_⟩
    exact absurd (hf.2 θ h2.symm) (not_le.2 (hK.trans_le h))
  rw [e]; exact regression_looked_level_compact hD hE hno K

/-- **Theorem 4** for data as in Theorem 3: from any start above the best flat law. -/
theorem looked_climb (hD : ∀ i, (D i).Legal) (hE : AllLooked D) (hno : ¬ ∃ h, WayOut D h) {θf θs : Fin (p + 2) → ℝ} (hf : IsFlatBest L D θf) (hs : IsLineBest L D θs) {lo hi : ℝ} (hlo : 0 < lo) {x : ℕ → Fin (p + 2) → ℝ}
    (h0 : 0 < x 0 0) (hx : lik L D θf < lik L D (x 0)) (hc : IsClimb (lik L D) (likGrad L D) {θ | 0 < θ 0} lo hi x) : Tendsto x atTop (𝓝 θs) :=
  regression_climb_converges right_open (fun _ h => hasFDeriv_lik hD (right_subset h)) (continuousOn_likGrad hD right_subset) hlo h0 (above_flat_compact hD hE hno hf hx) (fun _ h1 _ h2 => flat_is_best hD hno hs h1 h2) hc

/-- **Theorem 4**: so does one in the model's own parameters `η`, with `θ = ψ η`: `V` is the open set of the parameters, `χ` goes back, both are smooth, and `G` is the slope in `η`. Either the data are as in Theorem 1, or as in Theorem 3 with a start above the best flat law. -/
theorem line_climb_own (hD : ∀ i, (D i).Legal) (hno : ¬ ∃ h, WayOut D h) {θs : Fin (p + 2) → ℝ} (hs : IsLineBest L D θs) {V : Set (Fin (p + 2) → ℝ)} (hV : IsOpen V) {ψ χ : (Fin (p + 2) → ℝ) → Fin (p + 2) → ℝ}
    (hψ : ∀ η ∈ V, 0 < ψ η 0 ∧ χ (ψ η) = η) (hχ : ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → χ θ ∈ V ∧ ψ (χ θ) = θ) (hψ1 : ContDiffOn ℝ 1 ψ V) (hχ1 : ContDiffOn ℝ 1 χ {θ | 0 < θ 0})
    {G : (Fin (p + 2) → ℝ) → Fin (p + 2) → ℝ} (hG : ∀ η ∈ V, HasFDerivAt (fun η => lik L D (ψ η)) (dotMap (G η)) η) {lo hi : ℝ} (hlo : 0 < lo) {x : ℕ → Fin (p + 2) → ℝ} (h0 : x 0 ∈ V)
    (hstart : (∃ i, (D i).Ended) ∨ AllLooked D ∧ ∃ θf, IsFlatBest L D θf ∧ lik L D θf < lik L D (ψ (x 0)))
    (hc : IsClimb (fun η => lik L D (ψ η)) G V lo hi x) : Tendsto x atTop (𝓝 (χ θs)) ∧ Tendsto (fun k => ψ (x k)) atTop (𝓝 θs) := by
  refine climb_other_parameters (U := {θ | 0 < θ 0}) right_open (fun _ h => hasFDeriv_lik hD (right_subset h)) (continuousOn_likGrad hD right_subset) hV hψ hχ hψ1 hχ1 hG hlo h0 ?_ hs.1 (fun _ h1 _ h2 => flat_is_best hD hno hs h1 h2) hc
  rcases hstart with hE | ⟨hE, θf, hf, hx⟩
  · exact regression_level_compact hD hE hno _
  · exact above_flat_compact hD hE hno hf hx

/-! ## With the spread known -/

/-- The place with the known `b` and the others `κ`. -/
def held (b : ℝ) (κ : Fin (p + 1) → ℝ) : Fin (p + 2) → ℝ := vecCons b κ

/-- The slope in the others. -/
noncomputable def heldGrad (L : Law) (D : ι → SeenRow p) (b : ℝ) (κ : Fin (p + 1) → ℝ) : Fin (p + 1) → ℝ := vecTail (likGrad L D (held b κ))

lemma held_line (b : ℝ) (κ v : Fin (p + 1) → ℝ) (t : ℝ) : held b (κ + t • v) = held b κ + t • held 0 v := by
  funext i; refine Fin.cases ?_ (fun i => ?_) i <;> simp [held]

lemma hasFDeriv_heldPlace (b : ℝ) (κ : Fin (p + 1) → ℝ) : HasFDerivAt (held b) (LinearMap.toContinuousLinearMap { toFun := held (p := p) 0, map_add' := fun v w => by funext i; refine Fin.cases ?_ (fun i => ?_) i <;> simp [held], map_smul' := fun t v => by funext i; refine Fin.cases ?_ (fun i => ?_) i <;> simp [held] } : (Fin (p + 1) → ℝ) →L[ℝ] Fin (p + 2) → ℝ) κ := by
  refine hasFDerivAt_pi'.2 fun i => ?_
  refine Fin.cases ?_ (fun i => ?_) i
  · refine (hasFDerivAt_const b κ).congr_fderiv ?_
    ext v; simp [held]
  · refine (hasFDerivAt_apply i κ).congr_fderiv ?_
    ext v; simp [held]

/-- It is the slope. -/
lemma hasFDeriv_held (hD : ∀ i, (D i).Legal) {b : ℝ} (hb : 0 < b) (κ : Fin (p + 1) → ℝ) : HasFDerivAt (fun κ => lik L D (held b κ)) (dotMap (heldGrad L D b κ)) κ := by
  have dot0 : ∀ (g : Fin (p + 2) → ℝ) (v : Fin (p + 1) → ℝ), g ⬝ᵥ held 0 v = vecTail g ⬝ᵥ v := fun g v => by simp [held, dotProduct, Fin.sum_univ_succ, vecTail]
  refine ((hasFDeriv_lik (L := L) hD (right_subset (D := D) (show 0 < held b κ 0 from hb))).comp κ (hasFDeriv_heldPlace b κ)).congr_fderiv ?_
  ext v; exact dot0 _ v

lemma continuousOn_heldGrad (hD : ∀ i, (D i).Legal) {b : ℝ} (hb : 0 < b) : ContinuousOn (heldGrad L D b) univ := by
  have cheld : Continuous (held (p := p) b) := continuous_iff_continuousAt.2 fun κ => (hasFDeriv_heldPlace b κ).continuousAt
  have a : ContinuousOn (fun κ => likGrad L D (held b κ)) univ := (continuousOn_likGrad (U := {θ | 0 < θ 0}) hD right_subset).comp cheld.continuousOn fun κ _ => hb
  exact continuousOn_pi.2 fun i => continuousOn_pi.1 a i.succ

lemma held_level_compact (hD : ∀ i, (D i).Legal) {b : ℝ} (hb : 0 < b) (hno : ¬ ∃ h, WayOut D h ∧ h 0 = 0) (K : ℝ) : IsCompact {κ : Fin (p + 1) → ℝ | κ ∈ univ ∧ K ≤ lik L D (held b κ)} := by
  have comp := held_compact (L := L) hD hb hno K
  have e : {κ : Fin (p + 1) → ℝ | κ ∈ univ ∧ K ≤ lik L D (held b κ)} = vecTail '' {θ : Fin (p + 2) → ℝ | θ 0 = b ∧ K ≤ lik L D θ} := by
    ext κ
    constructor
    · rintro ⟨-, h⟩; exact ⟨held b κ, ⟨rfl, h⟩, by simp [held]⟩
    · rintro ⟨θ, ⟨h1, h2⟩, rfl⟩
      have : held b (vecTail θ) = θ := by funext i; refine Fin.cases h1.symm (fun i => rfl) i
      exact ⟨mem_univ _, by rwa [this]⟩
  rw [e]
  exact comp.image (continuous_pi fun i => continuous_apply i.succ)

/-- Where the slope is 0 there is the best answer. -/
lemma held_flat_best (hD : ∀ i, (D i).Legal) [Nonempty ι] (hR : Ranked D) {b : ℝ} (hb : 0 < b) {κs : Fin (p + 1) → ℝ} (hs : IsBestAt L D b (held b κs)) {κ : Fin (p + 1) → ℝ} (hg : heldGrad L D b κ = 0) : κ = κs := by
  have conc := held_strictConcave (L := L) hD hR hb
  by_contra hne
  have ne : held b κs ≠ held b κ := fun h => hne (by have := congrArg vecTail h; simpa [held] using this.symm)
  have d : HasDerivAt (fun t : ℝ => lik L D (held b κ + t • (held b κs - held b κ))) 0 0 := by
    have e : held b κs - held b κ = held 0 (κs - κ) := by funext i; refine Fin.cases ?_ (fun i => ?_) i <;> simp [held]
    have h1 : HasDerivAt (fun t : ℝ => κ + t • (κs - κ)) (κs - κ) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (κs - κ)).const_add κ
    have a' : HasFDerivAt (fun κ => lik L D (held b κ)) (dotMap (heldGrad L D b κ)) (κ + (0 : ℝ) • (κs - κ)) := by simpa using hasFDeriv_held (L := L) hD hb κ
    have := a'.comp_hasDerivAt (0 : ℝ) h1
    rw [hg, dotMap_apply, zero_dotProduct] at this
    rw [e]
    refine this.congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)
    show _ = lik L D (held b (κ + t • (κs - κ)))
    rw [held_line]
  have := below_flat conc (show held b κ ∈ {θ : Fin (p + 2) → ℝ | θ 0 = b} from rfl) (show held b κs ∈ {θ : Fin (p + 2) → ℝ | θ 0 = b} from rfl) ne d
  linarith [hs.2 (held b κ) rfl]

/-- **Theorem 6** of regressions.rst, last sentence: with `b` known a climb gets to the best answer from any start. -/
theorem held_climb (hD : ∀ i, (D i).Legal) [Nonempty ι] (hR : Ranked D) {b : ℝ} (hb : 0 < b) (hno : ¬ ∃ h, WayOut D h ∧ h 0 = 0) {κs : Fin (p + 1) → ℝ} (hs : IsBestAt L D b (held b κs)) {lo hi : ℝ} (hlo : 0 < lo)
    {x : ℕ → Fin (p + 1) → ℝ} (hc : IsClimb (fun κ => lik L D (held b κ)) (heldGrad L D b) univ lo hi x) : Tendsto x atTop (𝓝 κs) :=
  regression_climb_converges isOpen_univ (fun κ _ => hasFDeriv_held hD hb κ) (continuousOn_heldGrad hD hb) hlo (mem_univ _) (held_level_compact hD hb hno _) (fun _ _ _ hg => held_flat_best hD hR hb hs hg) hc

end Surpyval.RegressionsClimbs

#print axioms Surpyval.RegressionsClimbs.hasFDeriv_lik
#print axioms Surpyval.RegressionsClimbs.line_climb
#print axioms Surpyval.RegressionsClimbs.looked_climb
#print axioms Surpyval.RegressionsClimbs.line_climb_own
#print axioms Surpyval.RegressionsClimbs.held_climb
