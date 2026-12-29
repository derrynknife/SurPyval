import SurpyvalProofs.TruncatedRegressionsEnough

/-!
# One peak at most

Theorem 10 and Corollary 13 of `docs/proofs/truncated_regressions.rst`. Each kind of data has coordinates in which the log-likelihood is strictly concave: those of the smallest
value's law with `log b` taken into the constant, `(b k, b²)` for the normal law, and `(k, b)` itself without windows.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

/-! ## What is strictly concave has one peak at most, in any coordinates -/

section charts
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {M : Set E}

lemma concave_peak {G : E → ℝ} (hG : StrictConcaveOn ℝ M G) {y : E} (hy : y ∈ M) (h : HasFDerivAt G (0 : E →L[ℝ] ℝ) y ∨ IsLocalMax G y) :
    ∀ y' ∈ M, y' ≠ y → G y' < G y := by
  have best : Highest G M y := by
    rcases h with h | h
    · refine GeneralBest.highest_of_flat hG.concaveOn hy fun z _ => ?_
      have d : HasDerivAt (fun t : ℝ => y + t • (z - y)) (z - y) 0 := by
        simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (z - y)).const_add y
      have h' : HasFDerivAt G (0 : E →L[ℝ] ℝ) (y + (0 : ℝ) • (z - y)) := by simpa using h
      have k := h'.comp_hasDerivAt (l := G) (0 : ℝ) d
      rw [_root_.zero_apply] at k
      exact k
    · exact GeneralBest.highest_of_top hG.concaveOn ⟨hy, h.mono fun z hz _ => hz⟩
  exact fun y' h' hne => GeneralBest.highest_lt hG best h' hne

/-- A function that is strictly concave in the coordinates `y`, `θ = χ y`: a point where its slope is 0, or that is highest near by, is higher than every other. -/
lemma peak_by_chart {ℓ G : E → ℝ} (hG : StrictConcaveOn ℝ M G) (hM : IsOpen M) {χ η : E → E} (hη : MapsTo η M M) (left : ∀ θ ∈ M, χ (η θ) = θ) (hχ : ∀ y ∈ M, DifferentiableAt ℝ χ y)
    (same : ∀ y ∈ M, G y = ℓ (χ y)) {θ : E} (hθ : θ ∈ M) (h : HasFDerivAt ℓ (0 : E →L[ℝ] ℝ) θ ∨ IsLocalMax ℓ θ) : ∀ θ' ∈ M, θ' ≠ θ → ℓ θ' < ℓ θ := by
  have near : G =ᶠ[𝓝 (η θ)] ℓ ∘ χ := by filter_upwards [hM.mem_nhds (hη hθ)] with y hy using same y hy
  have peak := concave_peak hG (hη hθ) (by
    rcases h with h | h
    · left
      have a : HasFDerivAt ℓ (0 : E →L[ℝ] ℝ) (χ (η θ)) := by rwa [left θ hθ]
      have := a.comp (η θ) (hχ _ (hη hθ)).hasFDerivAt
      rw [ContinuousLinearMap.zero_comp] at this
      exact this.congr_of_eventuallyEq near
    · right
      have c : Tendsto χ (𝓝 (η θ)) (𝓝 θ) := by simpa [left θ hθ] using (hχ _ (hη hθ)).continuousAt.tendsto
      have e : G (η θ) = ℓ θ := by rw [same _ (hη hθ), left θ hθ]
      filter_upwards [near, c.eventually h] with y h1 h2
      rw [h1, e]; exact h2)
  intro θ' h' hne
  have := peak (η θ') (hη h') fun e => hne (by rw [← left θ' h', e, left θ hθ])
  rwa [same _ (hη h'), same _ (hη hθ), left _ h', left _ hθ] at this

end charts

section rows
variable {ι : Type*} [Fintype ι] {p : ℕ} {rows : ι → LineRow} {x : ι → Fin p → ℝ}

/-- The half-space `b > 0`. -/
def halfSpace (p : ℕ) : Set ((Fin p → ℝ) × ℝ) := {θ | 0 < θ.2}

lemma isOpen_halfSpace (p : ℕ) : IsOpen (halfSpace p) := isOpen_lt continuous_const continuous_snd

lemma convex_halfSpace (p : ℕ) : Convex ℝ (halfSpace p) := (convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.snd ℝ (Fin p → ℝ) ℝ)

/-- A row's predictor and the shape. -/
def atRow (x : Fin p → ℝ) (θ : (Fin p → ℝ) × ℝ) : ℝ × ℝ := (x ⬝ᵥ θ.1, θ.2)

lemma atRow_mix (x : Fin p → ℝ) (θ θ' : (Fin p → ℝ) × ℝ) (s t : ℝ) : atRow x (s • θ + t • θ') = s • atRow x θ + t • atRow x θ' := by
  simp [atRow, dotProduct_add, dotProduct_smul]

/-- A sum over the rows is strictly concave if each part is concave in the row's own two numbers, and strictly so for one row at least between any two points. -/
lemma strict_sum {M : Set ((Fin p → ℝ) × ℝ)} (hM : Convex ℝ M) {D : Set (ℝ × ℝ)} (hD : ∀ θ ∈ M, ∀ i, atRow (x i) θ ∈ D) {w : ι → ℝ} (hw : ∀ i, 0 < w i) {T : ι → ℝ × ℝ → ℝ}
    (hT : ∀ i, ConcaveOn ℝ D (T i))
    (hs : ∀ θ ∈ M, ∀ θ' ∈ M, θ ≠ θ' → ∀ s t : ℝ, 0 < s → 0 < t → s + t = 1 → ∃ i, s * T i (atRow (x i) θ) + t * T i (atRow (x i) θ') < T i (atRow (x i) (s • θ + t • θ'))) :
    StrictConcaveOn ℝ M fun θ => ∑ i, w i * T i (atRow (x i) θ) := by
  refine ⟨hM, fun θ h θ' h' hne s t h0 h1 hst => ?_⟩
  obtain ⟨i0, hi0⟩ := hs θ h θ' h' hne s t h0 h1 hst
  simp only [smul_eq_mul, Finset.mul_sum]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_lt_sum (fun i _ => ?_) ⟨i0, Finset.mem_univ _, ?_⟩
  · have := (hT i).2 (hD θ h i) (hD θ' h' i) h0.le h1.le hst
    rw [← atRow_mix, smul_eq_mul, smul_eq_mul] at this
    nlinarith [mul_le_mul_of_nonneg_left this (hw i).le]
  · nlinarith [mul_lt_mul_of_pos_left hi0 (hw i0)]

/-- With covariates of full rank two points have different numbers for some row. -/
lemma rows_differ [Nonempty ι] (hrank : LawFullRank x) {θ θ' : (Fin p → ℝ) × ℝ} (hne : θ ≠ θ') : ∃ i, atRow (x i) θ ≠ atRow (x i) θ' := by
  by_contra hn
  push Not at hn
  refine hne (Prod.ext ?_ (show (atRow (x (Classical.arbitrary ι)) θ).2 = (atRow (x (Classical.arbitrary ι)) θ').2 from congrArg Prod.snd (hn _)))
  rw [← sub_eq_zero]
  exact hrank _ fun i => by rw [dotProduct_sub, sub_eq_zero]; exact congrArg Prod.fst (hn i)

/-- The same with each part strictly concave. -/
lemma strict_sum' [Nonempty ι] (hrank : LawFullRank x) {M : Set ((Fin p → ℝ) × ℝ)} (hM : Convex ℝ M) {D : Set (ℝ × ℝ)} (hD : ∀ θ ∈ M, ∀ i, atRow (x i) θ ∈ D) {w : ι → ℝ}
    (hw : ∀ i, 0 < w i) {T : ι → ℝ × ℝ → ℝ} (hT : ∀ i, StrictConcaveOn ℝ D (T i)) : StrictConcaveOn ℝ M fun θ => ∑ i, w i * T i (atRow (x i) θ) :=
  strict_sum hM hD hw (fun i => (hT i).concaveOn) fun θ h θ' h' hne s t h0 h1 hst => by
    obtain ⟨i, hi⟩ := rows_differ hrank hne
    refine ⟨i, ?_⟩
    have := (hT i).2 (hD θ h i) (hD θ' h' i) hi h0 h1 hst
    rwa [← atRow_mix] at this

/-! ## (a) The smallest value's law, failures and running units with late entry -/

/-- Numbers `(μ, b)` with `b > 0`. -/
def upper : Set (ℝ × ℝ) := {q | 0 < q.2}

lemma JE_strict {A : EReal} {B : ℝ} (hAB : A < B) : StrictConvexOn ℝ (Ioi 0) (JE A B) := by
  induction A with
  | bot =>
    have lin : ConvexOn ℝ (Ioi (0 : ℝ)) fun b => b * B := by
      refine ⟨convex_Ioi 0, fun x _ y _ s t _ _ _ => le_of_eq ?_⟩
      simp only [smul_eq_mul]; ring
    exact lin.sub_strictConcaveOn strictConcaveOn_log_Ioi
  | top => exact absurd hAB (not_lt.2 le_top)
  | coe a => exact (J_convex (EReal.coe_lt_coe_iff.1 hAB)).subset (subset_univ _) (convex_Ioi 0)

/-- The hazard run through is strictly convex in `(μ, b)`, wherever `J` is strictly convex in `b`. -/
lemma hazard_strict {S : Set ℝ} {A : EReal} {B : ℝ} (hJ : StrictConvexOn ℝ S (JE A B)) : StrictConvexOn ℝ {q : ℝ × ℝ | q.2 ∈ S} fun q => hazIn q.1 q.2 A B := by
  refine ⟨hJ.1.linear_preimage (LinearMap.snd ℝ ℝ ℝ), fun q h q' h' hne s t h0 h1 hst => ?_⟩
  simp only [hazIn, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
  by_cases e : q.2 = q'.2
  · have hμ : q.1 ≠ q'.1 := fun h => hne (Prod.ext h e)
    rw [← e, show s * q.2 + t * q.2 = q.2 by rw [← add_mul, hst, one_mul]]
    have := strictConvexOn_exp.2 (mem_univ (q.1 + JE A B q.2)) (mem_univ (q'.1 + JE A B q.2)) (fun h => hμ (add_right_cancel h)) h0 h1 hst
    simp only [smul_eq_mul] at this
    refine (le_of_eq ?_).trans_lt this
    congr 1; linear_combination -JE A B q.2 * hst
  · have a := hJ.2 h h' e h0 h1 hst
    simp only [smul_eq_mul] at a
    have c := convexOn_exp.2 (mem_univ (q.1 + JE A B q.2)) (mem_univ (q'.1 + JE A B q'.2)) h0.le h1.le hst
    simp only [smul_eq_mul] at c
    exact (exp_lt_exp.2 (by linarith)).trans_le c

/-- An exact failure or a unit still running, in a window without an upper end. -/
def Followed (row : LineRow) : Prop := row.r = ⊤ ∧ (Exact row ∨ ∃ s : ℝ, row.seen = .within s ⊤)

/-- What such a row adds: `μ + b s` or 0, less the hazard run through. -/
lemma followed_row {row : LineRow} (hr : row.Legal) (hsay : row.Says) (hf : Followed row) :
    ∃ (s : ℝ) (a : ℝ), row.l < s ∧ ∀ μ b : ℝ, 0 < b → smallRow row μ b = a * (μ + b * s) - hazIn μ b row.l s := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hr1, ⟨s, hs⟩ | ⟨s, hs⟩⟩ := hf
  · simp only at hr1 hs
    subst hr1 hs
    exact ⟨s, 1, hr.2.1, fun μ b _ => by simp [smallRow]⟩
  · simp only at hr1 hs
    subst hr1 hs
    have hl : l < (s : EReal) := by simpa [LineRow.Says] using hsay
    refine ⟨s, 0, hl, fun μ b hb => ?_⟩
    simp only [smallRow]
    rw [hazIn_eq hl hb]; simp

lemma lin_concave {D : Set (ℝ × ℝ)} (hD : Convex ℝ D) (a s : ℝ) : ConcaveOn ℝ D fun q : ℝ × ℝ => a * (q.1 + q.2 * s) :=
  ⟨hD, fun q _ q' _ u v _ _ _ => le_of_eq (by simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring)⟩

lemma followed_strict {row : LineRow} (hr : row.Legal) (hsay : row.Says) (hf : Followed row) : StrictConcaveOn ℝ upper fun q => smallRow row q.1 q.2 := by
  obtain ⟨s, a, hs, e⟩ := followed_row hr hsay hf
  have k := (lin_concave (hazard_strict (JE_strict hs)).1 a s).sub_strictConvexOn (hazard_strict (JE_strict hs))
  exact k.congr fun q hq => (e q.1 q.2 hq).symm

/-- `log b` taken into the constant: `o` is the mix of the covariates that is 1 for every row. -/
noncomputable def intoConstant (o : Fin p → ℝ) (θ : (Fin p → ℝ) × ℝ) : (Fin p → ℝ) × ℝ := (θ.1 + log θ.2 • o, θ.2)
noncomputable def outOfConstant (o : Fin p → ℝ) (θ : (Fin p → ℝ) × ℝ) : (Fin p → ℝ) × ℝ := (θ.1 - log θ.2 • o, θ.2)

/-- The log-likelihood in those coordinates. -/
noncomputable def smallSum (rows : ι → LineRow) (x : ι → Fin p → ℝ) (θ : (Fin p → ℝ) × ℝ) : ℝ := ∑ i, (rows i).n * smallRow (rows i) (atRow (x i) θ).1 (atRow (x i) θ).2

lemma smallSum_eq (hr : ∀ i, (rows i).Legal) {o : Fin p → ℝ} (ho : ∀ i, x i ⬝ᵥ o = 1) {θ : (Fin p → ℝ) × ℝ} (hθ : 0 < θ.2) :
    smallSum rows x θ = lawLik smallF smallDens rows x (outOfConstant o θ) := by
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [atRow, outOfConstant]
  rw [← smallest_row (hr i) hθ, dotProduct_sub, dotProduct_smul, ho i, smul_eq_mul, mul_one]

lemma smallSum_strict [Nonempty ι] (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hf : ∀ i, Followed (rows i)) (hrank : LawFullRank x) :
    StrictConcaveOn ℝ (halfSpace p) (smallSum rows x) :=
  strict_sum' (D := upper) (T := fun i q => smallRow (rows i) q.1 q.2) hrank (convex_halfSpace p) (fun _ hθ _ => hθ) (fun i => (hr i).1) fun i => followed_strict (hr i) (hsay i) (hf i)

/-- **Theorem 10 (a)** of truncated_regressions.rst. The law is the smallest value's, and each row is an exact failure or a unit still running, in a window without an upper end; the
covariates have full rank, with a constant among their mixes. Then a point where the slope of the log-likelihood is 0, or that is highest near by, is higher than every other. So there is
at most one such point. -/
theorem one_peak_followed [Nonempty ι] (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hf : ∀ i, Followed (rows i)) (hrank : LawFullRank x) (ho : ∃ o, ∀ i, x i ⬝ᵥ o = 1)
    {θ : (Fin p → ℝ) × ℝ} (hθ : 0 < θ.2) (h : HasFDerivAt (lawLik smallF smallDens rows x) (0 : (Fin p → ℝ) × ℝ →L[ℝ] ℝ) θ ∨ IsLocalMax (lawLik smallF smallDens rows x) θ) :
    ∀ θ' : (Fin p → ℝ) × ℝ, 0 < θ'.2 → θ' ≠ θ → lawLik smallF smallDens rows x θ' < lawLik smallF smallDens rows x θ := by
  obtain ⟨o, ho⟩ := ho
  refine peak_by_chart (smallSum_strict hr hsay hf hrank) (isOpen_halfSpace p) (χ := outOfConstant o) (η := intoConstant o) (fun _ h => h) (fun θ _ => ?_) (fun y hy => ?_)
    (fun y hy => smallSum_eq hr ho hy) hθ h
  · simp [intoConstant, outOfConstant]
  · have : y.2 ≠ 0 := (show 0 < y.2 from hy).ne'
    unfold outOfConstant
    exact (differentiableAt_fst.sub ((differentiableAt_snd.log this).smul_const o)).prodMk differentiableAt_snd

/-- **Corollary 13** of truncated_regressions.rst. With the shape held at any `b > 0`, for the same law and rows, the log-likelihood is strictly concave in `k`; so a point where its slope
is 0, or that is highest near by, is higher than every other. -/
theorem one_peak_held [Nonempty ι] (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hf : ∀ i, Followed (rows i)) (hrank : LawFullRank x) (ho : ∃ o, ∀ i, x i ⬝ᵥ o = 1) {b : ℝ}
    (hb : 0 < b) : StrictConcaveOn ℝ univ (fun k => lawLik smallF smallDens rows x (k, b)) ∧
      ∀ k, (HasFDerivAt (fun k => lawLik smallF smallDens rows x (k, b)) (0 : (Fin p → ℝ) →L[ℝ] ℝ) k ∨ IsLocalMax (fun k => lawLik smallF smallDens rows x (k, b)) k) →
        ∀ k', k' ≠ k → lawLik smallF smallDens rows x (k', b) < lawLik smallF smallDens rows x (k, b) := by
  obtain ⟨o, ho⟩ := ho
  have e : ∀ k, lawLik smallF smallDens rows x (k, b) = smallSum rows x (k + log b • o, b) := fun k => by
    rw [smallSum_eq hr ho (θ := (k + log b • o, b)) hb]; simp [outOfConstant]
  have st : StrictConcaveOn ℝ univ (fun k => lawLik smallF smallDens rows x (k, b)) := by
    refine ⟨convex_univ, fun k _ k' _ hne s t h0 h1 hst => ?_⟩
    simp only [e]
    have := (smallSum_strict hr hsay hf hrank).2 (show (k + log b • o, b) ∈ halfSpace p from hb) (show (k' + log b • o, b) ∈ halfSpace p from hb)
      (fun h => hne (add_right_cancel (congrArg Prod.fst h))) h0 h1 hst
    refine this.trans_le (le_of_eq (congrArg _ ?_))
    ext j
    · simp only [Prod.fst_add, Prod.smul_fst, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; linear_combination (log b * o j) * hst
    · simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]; linear_combination b * hst
  exact ⟨st, fun k h k' hne => concave_peak st (mem_univ k) h k' (mem_univ _) hne⟩

/-! ## (b) The normal law, exact failures in any windows -/

/-- **Lemma 10**, strictly: `I_AB` is strictly convex where it is finite. -/
theorem logWhole_strict {A B : EReal} (hAB : A < B) : StrictConvexOn ℝ (There A B) (logWhole A B) := by
  refine ⟨(logWhole_convex hAB).1, fun θ h θ' h' hne a b ha hb hab => ?_⟩
  have X := whole_there hAB h
  have Y := whole_there hAB h'
  have hm := there_mix h h' ha.le hb.le hab
  have M := whole_there hAB hm
  set c := a * logWhole A B θ + b * logWhole A B θ' with hc
  set f : ℝ → ℝ := fun v => exp c * (a / whole A B θ * exp (expo θ v) + b / whole A B θ' * exp (expo θ' v)) - exp (expo (a • θ + b • θ') v) with hf
  have e : ∀ v, exp (expo (a • θ + b • θ') v) = exp c * exp (a * (expo θ v - logWhole A B θ) + b * (expo θ' v - logWhole A B θ')) := fun v => by
    rw [← exp_add, expo_mix, hc]; ring_nf
  have e' : ∀ v, a / whole A B θ * exp (expo θ v) + b / whole A B θ' * exp (expo θ' v) = a * exp (expo θ v - logWhole A B θ) + b * exp (expo θ' v - logWhole A B θ') := fun v => by
    rw [exp_sub, exp_sub, logWhole, logWhole, exp_log X, exp_log Y]; ring
  have nonneg : ∀ v, 0 ≤ f v := fun v => by
    have := convexOn_exp.2 (mem_univ (expo θ v - logWhole A B θ)) (mem_univ (expo θ' v - logWhole A B θ')) ha.le hb.le hab
    simp only [smul_eq_mul] at this
    simp only [hf, e, e']
    exact sub_nonneg.2 (mul_le_mul_of_nonneg_left this (exp_pos c).le)
  have pos : ∀ v, expo θ v - logWhole A B θ ≠ expo θ' v - logWhole A B θ' → 0 < f v := fun v hv => by
    have := strictConvexOn_exp.2 (mem_univ (expo θ v - logWhole A B θ)) (mem_univ (expo θ' v - logWhole A B θ')) hv ha hb hab
    simp only [smul_eq_mul] at this
    simp only [hf, e, e']
    exact sub_pos.2 (mul_lt_mul_of_pos_left this (exp_pos c))
  -- somewhere the two are not the same: a quadratic is constant on no interval
  obtain ⟨v1, hv1, hne1⟩ : ∃ v ∈ ages A B, expo θ v - logWhole A B θ ≠ expo θ' v - logWhole A B θ' := by
    by_contra hn
    push Not at hn
    obtain ⟨v0, h0⟩ := ages_nonempty hAB
    obtain ⟨δ, δ0, hδ⟩ := Metric.isOpen_iff.1 (isOpen_ages A B) v0 h0
    have q1 := hn (v0 + δ / 2) (hδ (by rw [Metric.mem_ball, Real.dist_eq, add_sub_cancel_left, abs_of_pos (by linarith)]; linarith))
    have q2 := hn (v0 - δ / 2) (hδ (by rw [Metric.mem_ball, Real.dist_eq, sub_sub_cancel_left, abs_neg, abs_of_pos (by linarith)]; linarith))
    have q0 := hn v0 h0
    simp only [expo] at q0 q1 q2
    have s2 : θ.2 = θ'.2 := by
      have : (θ.2 - θ'.2) * (δ / 2) ^ 2 = 0 := by linear_combination -q1 - q2 + 2 * q0
      rcases mul_eq_zero.1 this with h | h
      · linarith
      · exact absurd h (by positivity)
    have s1 : θ.1 = θ'.1 := by
      rw [s2] at q1 q2
      have : (θ.1 - θ'.1) * δ = 0 := by linear_combination -q1 + q2
      rcases mul_eq_zero.1 this with h | h
      · linarith
      · exact absurd h δ0.ne'
    exact hne (Prod.ext s1 s2)
  have int : IntegrableOn (fun v => a / whole A B θ * exp (expo θ v) + b / whole A B θ' * exp (expo θ' v)) (ages A B) := (h.const_mul _).add (h'.const_mul _)
  have fint : IntegrableOn f (ages A B) := (int.const_mul (exp c)).sub hm
  have fc : Continuous f := by
    have := expo_continuous θ; have := expo_continuous θ'; have := expo_continuous (a • θ + b • θ')
    simp only [hf]; fun_prop
  have ipos : 0 < ∫ v in ages A B, f v := by
    refine (setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall nonneg) fint).2 ?_
    exact ((isOpen_ne_fun fc continuous_const).inter (isOpen_ages A B)).measure_pos volume ⟨v1, (pos v1 hne1).ne', hv1⟩
  have val : ∫ v in ages A B, f v = exp c - whole A B (a • θ + b • θ') := by
    simp only [hf]
    rw [integral_sub (int.const_mul (exp c)) hm, integral_const_mul, integral_add (h.const_mul _) (h'.const_mul _), integral_const_mul, integral_const_mul]
    show exp c * (a / whole A B θ * whole A B θ + b / whole A B θ' * whole A B θ') - _ = _
    rw [div_mul_cancel₀ _ X.ne', div_mul_cancel₀ _ Y.ne', hab, mul_one]; rfl
  show log _ < a • logWhole A B θ + b • logWhole A B θ'
  rw [smul_eq_mul, smul_eq_mul, ← hc, log_lt_iff_lt_exp M]; linarith

lemma legal_window {row : LineRow} (hr : row.Legal) : row.l < row.r := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact hr.2.1.trans_le hr.2.2
  | within A B => exact hr.2.1.trans_lt (hr.2.2.1.trans_le hr.2.2.2)

lemma exact_normal_strict {row : LineRow} (hr : row.Legal) (he : Exact row) : StrictConcaveOn ℝ upper (normalRow row) := by
  obtain ⟨s, hs⟩ := he
  have w := legal_window hr
  have k := (logWhole_strict w).subset (fun q hq => there_of_pos hq) ((convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.snd ℝ ℝ ℝ))
  have lin : ConcaveOn ℝ upper fun q => expo q s :=
    ⟨k.1, fun q _ q' _ u v _ _ _ => le_of_eq (by simp only [smul_eq_mul]; rw [expo_mix])⟩
  refine (lin.sub_strictConvexOn k).congr fun q _ => ?_
  simp [normalRow, hs]

/-- `(b k, b²)`, and back. -/
noncomputable def toNatural (θ : (Fin p → ℝ) × ℝ) : (Fin p → ℝ) × ℝ := (θ.2 • θ.1, θ.2 ^ 2)
noncomputable def ofNatural (θ : (Fin p → ℝ) × ℝ) : (Fin p → ℝ) × ℝ := ((√θ.2)⁻¹ • θ.1, √θ.2)

/-- The log-likelihood in those coordinates. -/
noncomputable def normalSum (rows : ι → LineRow) (x : ι → Fin p → ℝ) (θ : (Fin p → ℝ) × ℝ) : ℝ := ∑ i, (rows i).n * normalRow (rows i) (atRow (x i) θ)

lemma normalSum_eq (hr : ∀ i, (rows i).Legal) {θ : (Fin p → ℝ) × ℝ} (hθ : 0 < θ.2) : normalSum rows x θ = lawLik normF normDens rows x (ofNatural θ) := by
  refine Finset.sum_congr rfl fun i _ => ?_
  have hs := sqrt_pos.2 hθ
  simp only [atRow, ofNatural]
  rw [normal_row (hr i) hs, dotProduct_smul, smul_eq_mul, sq_sqrt hθ.le, mul_inv_cancel_left₀ hs.ne']

lemma normalSum_strict [Nonempty ι] (hr : ∀ i, (rows i).Legal) (he : ∀ i, Exact (rows i)) (hrank : LawFullRank x) : StrictConcaveOn ℝ (halfSpace p) (normalSum rows x) :=
  strict_sum' (D := upper) hrank (convex_halfSpace p) (fun _ hθ _ => hθ) (fun i => (hr i).1) fun i => exact_normal_strict (hr i) (he i)

/-- **Theorem 10 (b)** of truncated_regressions.rst. The law is the normal, each row is an exact failure, in any window, and the covariates have full rank. Then a point where the slope of
the log-likelihood is 0, or that is highest near by, is higher than every other. -/
theorem one_peak_normal [Nonempty ι] (hr : ∀ i, (rows i).Legal) (he : ∀ i, Exact (rows i)) (hrank : LawFullRank x)
    {θ : (Fin p → ℝ) × ℝ} (hθ : 0 < θ.2) (h : HasFDerivAt (lawLik normF normDens rows x) (0 : (Fin p → ℝ) × ℝ →L[ℝ] ℝ) θ ∨ IsLocalMax (lawLik normF normDens rows x) θ) :
    ∀ θ' : (Fin p → ℝ) × ℝ, 0 < θ'.2 → θ' ≠ θ → lawLik normF normDens rows x θ' < lawLik normF normDens rows x θ := by
  refine peak_by_chart (normalSum_strict hr he hrank) (isOpen_halfSpace p) (χ := ofNatural) (η := toNatural) (fun θ h => show 0 < θ.2 ^ 2 from pow_pos h 2) (fun θ h => ?_) (fun y hy => ?_)
    (fun y hy => normalSum_eq hr hy) hθ h
  · have h0 : 0 < θ.2 := h
    simp only [ofNatural, toNatural]
    rw [sqrt_sq h0.le, inv_smul_smul₀ h0.ne']
  · have h0 : 0 < y.2 := hy
    have d : DifferentiableAt ℝ (fun θ : (Fin p → ℝ) × ℝ => √θ.2) y := differentiableAt_snd.sqrt h0.ne'
    unfold ofNatural
    exact ((d.inv (sqrt_pos.2 h0).ne').smul differentiableAt_fst).prodMk d

/-! ## (c) No windows, any of the three laws -/

/-- A finite end of what is known of the row. -/
def FiniteEnd (row : LineRow) (v : ℝ) : Prop := StartsAt row v ∨ EndsAt row v

variable {F g ψ : ℝ → ℝ}

/-- Without a window what a row adds is concave in `(μ, b)`, and strictly between two places that differ at a finite end of it, or for an exact failure in the shape. -/
lemma no_window_concave (h : Peaked F g ψ) {row : LineRow} (hr : row.Legal) (hw : row.l = ⊥ ∧ row.r = ⊤) :
    ConcaveOn ℝ upper (fun q => rowTerm F g row q.1 q.2) ∧ ∀ q ∈ upper, ∀ q' ∈ upper, ((∃ v, FiniteEnd row v ∧ q.1 + q.2 * v ≠ q'.1 + q'.2 * v) ∨ Exact row ∧ q.2 ≠ q'.2) →
      ∀ s t : ℝ, 0 < s → 0 < t → s + t = 1 → s * rowTerm F g row q.1 q.2 + t * rowTerm F g row q'.1 q'.2 < rowTerm F g row (s • q + t • q').1 (s • q + t • q').2 := by
  have cu : Convex ℝ upper := (convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.snd ℝ ℝ ℝ)
  have hL := h.toLogConcaveLaw
  have z : ∀ (q q' : ℝ × ℝ) (s t v : ℝ), (s • q + t • q').1 + (s • q + t • q').2 * v = s * (q.1 + q.2 * v) + t * (q'.1 + q'.2 * v) := fun q q' s t v => by
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨rfl, rfl⟩ := hw
  have one : ∀ μ b, log (chanceIn F μ b ⊥ ⊤) = 0 := fun μ b => by simp [chanceIn]
  cases seen with
  | «at» y =>
    have e : ∀ q ∈ upper, rowTerm F g ⟨.at y, ⊥, ⊤, n⟩ q.1 q.2 = log q.2 + log (g (q.1 + q.2 * y)) := fun q hq => by
      show log (q.2 * g (q.1 + q.2 * y)) - log (chanceIn F q.1 q.2 ⊥ ⊤) = _
      rw [one, sub_zero, log_mul (show 0 < q.2 from hq).ne' (h.pos _).ne']
    have m : ∀ q ∈ upper, ∀ q' ∈ upper, ∀ s t : ℝ, 0 ≤ s → 0 ≤ t → s + t = 1 → s • q + t • q' ∈ upper := fun q h1 q' h2 s t a b c => cu h1 h2 a b c
    refine ⟨⟨cu, fun q h1 q' h2 s t a b c => ?_⟩, fun q h1 q' h2 hne s t a b c => ?_⟩
    · simp only
      rw [e q h1, e q' h2, e _ (m q h1 q' h2 s t a b c), z]
      have k1 := strictConcaveOn_log_Ioi.concaveOn.2 h1 h2 a b c
      have k2 := hL.log_density_concave.2 (mem_univ (q.1 + q.2 * y)) (mem_univ (q'.1 + q'.2 * y)) a b c
      simp only [smul_eq_mul] at k1 k2 ⊢
      simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]; linarith
    · rw [e q h1, e q' h2, e _ (m q h1 q' h2 s t a.le b.le c), z]
      have k1 := strictConcaveOn_log_Ioi.concaveOn.2 h1 h2 a.le b.le c
      have k2 := hL.log_density_concave.2 (mem_univ (q.1 + q.2 * y)) (mem_univ (q'.1 + q'.2 * y)) a.le b.le c
      simp only [smul_eq_mul] at k1 k2
      simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]
      rcases hne with ⟨v, hv, hne⟩ | ⟨-, hne⟩
      · have : y = v := by rcases hv with hv | hv <;> exact hv
        subst this
        have k3 := (hL.log_density_strictConcave h.strict).2 (mem_univ (q.1 + q.2 * y)) (mem_univ (q'.1 + q'.2 * y)) hne a b c
        simp only [smul_eq_mul] at k3; linarith
      · have k3 := strictConcaveOn_log_Ioi.2 h1 h2 hne a b c
        simp only [smul_eq_mul] at k3; linarith
  | within A B =>
    have e : ∀ q : ℝ × ℝ, rowTerm F g ⟨.within A B, ⊥, ⊤, n⟩ q.1 q.2 = log (chanceIn F q.1 q.2 A B) := fun q => by
      show log _ - log (chanceIn F q.1 q.2 ⊥ ⊤) = _
      rw [one, sub_zero]
    have hAB : A < B := hr.2.2.1
    simp only [e]
    have noex : ¬Exact ⟨.within A B, ⊥, ⊤, n⟩ := fun ⟨y, hy⟩ => by simp at hy
    induction A with
    | top => exact absurd hAB (not_lt.2 le_top)
    | bot =>
      induction B with
      | bot => exact absurd hAB (lt_irrefl _)
      | top =>
        simp only [one, mul_zero]
        refine ⟨concaveOn_const _ cu, fun q _ q' _ hne => ?_⟩
        rcases hne with ⟨v, hv, -⟩ | ⟨hx, -⟩
        · rcases hv with hv | hv <;> simp [StartsAt, EndsAt] at hv
        · exact absurd hx noex
      | coe B =>
        simp only [chanceIn, failedBy_coe, failedBy_bot, sub_zero, z]
        refine ⟨⟨cu, fun q h1 q' h2 s t a b c => ?_⟩, fun q h1 q' h2 hne s t a b c => ?_⟩
        · simp only [z]; exact hL.log_below_concave.2 (mem_univ _) (mem_univ _) a b c
        · refine (hL.log_below_strictConcave h.strict).2 (mem_univ _) (mem_univ _) ?_ a b c
          rcases hne with ⟨v, hv, hne⟩ | ⟨hx, -⟩
          · rcases hv with hv | hv
            · simp [StartsAt] at hv
            · obtain rfl : B = v := EReal.coe_eq_coe_iff.1 hv
              exact hne
          · exact absurd hx noex
    | coe A =>
      induction B with
      | bot => exact absurd hAB (not_lt.2 bot_le)
      | top =>
        simp only [chanceIn, failedBy_coe, failedBy_top, z]
        refine ⟨⟨cu, fun q h1 q' h2 s t a b c => ?_⟩, fun q h1 q' h2 hne s t a b c => ?_⟩
        · simp only [z]; exact hL.log_above_concave.2 (mem_univ _) (mem_univ _) a b c
        · refine (hL.log_above_strictConcave h.strict).2 (mem_univ _) (mem_univ _) ?_ a b c
          rcases hne with ⟨v, hv, hne⟩ | ⟨hx, -⟩
          · rcases hv with hv | hv
            · obtain rfl : A = v := EReal.coe_eq_coe_iff.1 hv
              exact hne
            · simp [EndsAt] at hv
          · exact absurd hx noex
      | coe B =>
        have lt : ∀ q ∈ upper, q.1 + q.2 * A < q.1 + q.2 * B := fun q hq => by
          have := mul_lt_mul_of_pos_left (EReal.coe_lt_coe_iff.1 hAB) (show 0 < q.2 from hq); linarith
        simp only [chanceIn, failedBy_coe, z]
        refine ⟨⟨cu, fun q h1 q' h2 s t a b c => ?_⟩, fun q h1 q' h2 hne s t a b c => ?_⟩
        · simp only [z]
          exact hL.log_range_concave.2 (show (q.1 + q.2 * A, q.1 + q.2 * B) ∈ {q : ℝ × ℝ | q.1 < q.2} from lt q h1) (show (q'.1 + q'.2 * A, q'.1 + q'.2 * B) ∈ {q : ℝ × ℝ | q.1 < q.2} from lt q' h2) a b c
        · refine (hL.log_range_strictConcave h.strict).2 (show (q.1 + q.2 * A, q.1 + q.2 * B) ∈ {q : ℝ × ℝ | q.1 < q.2} from lt q h1)
            (show (q'.1 + q'.2 * A, q'.1 + q'.2 * B) ∈ {q : ℝ × ℝ | q.1 < q.2} from lt q' h2) (fun he => ?_) a b c
          rcases hne with ⟨v, hv, hne⟩ | ⟨hx, -⟩
          · rcases hv with hv | hv
            · obtain rfl : A = v := EReal.coe_eq_coe_iff.1 hv
              exact hne (congrArg Prod.fst he)
            · obtain rfl : B = v := EReal.coe_eq_coe_iff.1 hv
              exact hne (congrArg Prod.snd he)
          · exact absurd hx noex

/-- A row that says something, without a window, has a finite end. -/
lemma has_end {row : LineRow} (hr : row.Legal) (hsay : row.Says) (hw : row.l = ⊥ ∧ row.r = ⊤) : ∃ v, FiniteEnd row v := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨rfl, rfl⟩ := hw
  cases seen with
  | «at» y => exact ⟨y, Or.inl rfl⟩
  | within A B =>
    have hAB : A < B := hr.2.2.1
    rcases hsay with e | e
    · induction A with
      | bot => exact absurd e (lt_irrefl _)
      | top => exact absurd hAB (not_lt.2 le_top)
      | coe A => exact ⟨A, Or.inl rfl⟩
    · induction B with
      | bot => exact absurd hAB (not_lt.2 bot_le)
      | top => exact absurd e (lt_irrefl _)
      | coe B => exact ⟨B, Or.inr rfl⟩

/-- **Theorem 10 (c)**, the step: without windows the log-likelihood is strictly concave in `(k, b)`. -/
lemma no_windows_strict (h : Peaked F g ψ) (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hw : ∀ i, (rows i).l = ⊥ ∧ (rows i).r = ⊤)
    (hd : ((∃ i, Exact (rows i)) ∧ LawFullRank x) ∨ ∀ (κ : Fin p → ℝ) (β : ℝ), (∀ i v, FiniteEnd (rows i) v → x i ⬝ᵥ κ + β * v = 0) → κ = 0 ∧ β = 0) :
    StrictConcaveOn ℝ (halfSpace p) (lawLik F g rows x) := by
  refine strict_sum (D := upper) (T := fun i q => rowTerm F g (rows i) q.1 q.2) (convex_halfSpace p) (fun _ hθ _ => hθ) (fun i => (hr i).1) (fun i => (no_window_concave h (hr i) (hw i)).1)
    fun θ h1 θ' h2 hne s t a b c => ?_
  have fin : ∀ i, ((∃ v, FiniteEnd (rows i) v ∧ (atRow (x i) θ).1 + (atRow (x i) θ).2 * v ≠ (atRow (x i) θ').1 + (atRow (x i) θ').2 * v) ∨ Exact (rows i) ∧ (atRow (x i) θ).2 ≠ (atRow (x i) θ').2) →
      s * rowTerm F g (rows i) (atRow (x i) θ).1 (atRow (x i) θ).2 + t * rowTerm F g (rows i) (atRow (x i) θ').1 (atRow (x i) θ').2 <
        rowTerm F g (rows i) (atRow (x i) (s • θ + t • θ')).1 (atRow (x i) (s • θ + t • θ')).2 := fun i hi => by
    rw [atRow_mix]; exact (no_window_concave h (hr i) (hw i)).2 _ h1 _ h2 hi s t a b c
  by_contra hn
  push Not at hn
  have all : ∀ i v, FiniteEnd (rows i) v → x i ⬝ᵥ (θ.1 - θ'.1) + (θ.2 - θ'.2) * v = 0 := fun i v hv => by
    by_contra h0
    refine absurd (fin i (Or.inl ⟨v, hv, fun e => h0 ?_⟩)) (not_lt.2 (hn i))
    simp only [atRow] at e
    rw [dotProduct_sub]; linarith
  have zero : θ.1 - θ'.1 = 0 ∧ θ.2 - θ'.2 = 0 := by
    rcases hd with ⟨⟨i, hi⟩, hrank⟩ | hd
    · have h0 : θ.2 = θ'.2 := by
        by_contra h0; exact absurd (fin i (Or.inr ⟨hi, h0⟩)) (not_lt.2 (hn i))
      refine ⟨hrank _ fun j => ?_, by linarith⟩
      obtain ⟨v, hv⟩ := has_end (hr j) (hsay j) (hw j)
      have := all j v hv
      rwa [h0, sub_self, zero_mul, add_zero] at this
    · exact hd _ _ all
  exact hne (Prod.ext (sub_eq_zero.1 zero.1) (sub_eq_zero.1 zero.2))

/-- **Theorem 10 (c)** of truncated_regressions.rst, for any of the three laws. No unit has a window, and either some row is an exact failure and the covariates have full rank, or no
`(κ, β) ≠ 0` has `x'κ + β v = 0` at every finite end `v` of a row. Then a point where the slope of the log-likelihood is 0, or that is highest near by, is higher than every other. -/
theorem one_peak_no_windows (h : Peaked F g ψ) (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hw : ∀ i, (rows i).l = ⊥ ∧ (rows i).r = ⊤)
    (hd : ((∃ i, Exact (rows i)) ∧ LawFullRank x) ∨ ∀ (κ : Fin p → ℝ) (β : ℝ), (∀ i v, FiniteEnd (rows i) v → x i ⬝ᵥ κ + β * v = 0) → κ = 0 ∧ β = 0)
    {θ : (Fin p → ℝ) × ℝ} (hθ : 0 < θ.2) (h' : HasFDerivAt (lawLik F g rows x) (0 : (Fin p → ℝ) × ℝ →L[ℝ] ℝ) θ ∨ IsLocalMax (lawLik F g rows x) θ) :
    ∀ θ' : (Fin p → ℝ) × ℝ, 0 < θ'.2 → θ' ≠ θ → lawLik F g rows x θ' < lawLik F g rows x θ :=
  concave_peak (no_windows_strict h hr hsay hw hd) hθ h'

end rows

#print axioms one_peak_followed
#print axioms one_peak_held
#print axioms one_peak_normal
#print axioms one_peak_no_windows

end Surpyval.TruncatedRegressions
