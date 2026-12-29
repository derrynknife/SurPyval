import SurpyvalProofs.CeilingParts

/-!
# The best value at each shape is within a parabola of its tangent

The general part of Lemma 1 of `docs/proofs/solved_many_peaks.rst`: `G (b, θ)` is a function with two derivatives, and bends
down in `θ`; `t b` is where it is highest in `θ` between `lo` and `hi`, which may be an end. Then there is one number `C` for
the whole stretch of the `b` such that the highest value `G (b, t b)` differs from its tangent at any `m`, whose slope is that
of `G` in `b` at the rate held, by at most `C (b - m) ^ 2 / 2` (`curve_near_tangent`).
-/

open Set Filter Topology

namespace Surpyval.SolvedManyPeaksBend

/-- The slope in the first number, the shape. -/
noncomputable def inShape (G : ℝ × ℝ → ℝ) (z : ℝ × ℝ) : ℝ := fderiv ℝ G z (1, 0)

/-- The slope in the second number, the rate. -/
noncomputable def inRate (G : ℝ × ℝ → ℝ) (z : ℝ × ℝ) : ℝ := fderiv ℝ G z (0, 1)

variable {G : ℝ × ℝ → ℝ} {O : Set (ℝ × ℝ)}

lemma inShape_smooth (hO : IsOpen O) {n : ℕ} (hG : ContDiffOn ℝ (n + 1) G O) : ContDiffOn ℝ n (inShape G) O :=
  (hG.fderiv_of_isOpen hO le_rfl).clm_apply contDiffOn_const

lemma inRate_smooth (hO : IsOpen O) {n : ℕ} (hG : ContDiffOn ℝ (n + 1) G O) : ContDiffOn ℝ n (inRate G) O :=
  (hG.fderiv_of_isOpen hO le_rfl).clm_apply contDiffOn_const

lemma hasDeriv_inShape (hO : IsOpen O) (hG : ContDiffOn ℝ 1 G O) {b θ : ℝ} (h : (b, θ) ∈ O) :
    HasDerivAt (fun b => G (b, θ)) (inShape G (b, θ)) b := by
  have h₁ := ((hG.differentiableOn one_ne_zero).differentiableAt (hO.mem_nhds h)).hasFDerivAt
  exact h₁.comp_hasDerivAt b ((hasDerivAt_id b).prodMk (hasDerivAt_const b θ))

lemma hasDeriv_inRate (hO : IsOpen O) (hG : ContDiffOn ℝ 1 G O) {b θ : ℝ} (h : (b, θ) ∈ O) :
    HasDerivAt (fun θ => G (b, θ)) (inRate G (b, θ)) θ := by
  have h₁ := ((hG.differentiableOn one_ne_zero).differentiableAt (hO.mem_nhds h)).hasFDerivAt
  exact h₁.comp_hasDerivAt θ ((hasDerivAt_const θ b).prodMk (hasDerivAt_id θ))

/-- A function whose slope is at most `T` in size moves by at most `T` times the way. -/
lemma moves_by {g g' : ℝ → ℝ} {a B T : ℝ} (h : ∀ x ∈ Icc a B, HasDerivAt g (g' x) x) (hT : ∀ x ∈ Icc a B, |g' x| ≤ T) {x y : ℝ}
    (hx : x ∈ Icc a B) (hy : y ∈ Icc a B) : |g y - g x| ≤ T * |y - x| := by
  have := (convex_Icc a B).norm_image_sub_le_of_norm_hasDerivWithin_le (fun z hz => (h z hz).hasDerivWithinAt)
    (fun z hz => by simpa using hT z hz) hx hy
  simpa using this

/-- What a better rate adds: with a slope of at most `s` in size towards it, and a bend of at least `μ`. -/
lemma adds_little {s μ d : ℝ} (hμ : 0 < μ) : s * d - μ * d ^ 2 / 2 ≤ s ^ 2 / (2 * μ) := by
  rw [le_div_iff₀ (by positivity)]
  nlinarith [sq_nonneg (s - μ * d)]

/-- **Lemma 1** of solved_many_peaks.rst, for any function of a shape and a rate with two derivatives that bends down in the
rate: with one number `C` for the whole stretch, the highest value over the rates stays within `C (b - m) ^ 2 / 2` of
its tangent. The slope of the tangent is that in the shape at the best rate held. -/
theorem curve_near_tangent (hO : IsOpen O) (hG : ContDiffOn ℝ 2 G O) {a B lo hi : ℝ} (hK : Icc a B ×ˢ Icc lo hi ⊆ O)
    (hbend : ∀ z ∈ Icc a B ×ˢ Icc lo hi, inRate (inRate G) z < 0) {t : ℝ → ℝ} (ht : ∀ b ∈ Icc a B, t b ∈ Icc lo hi)
    (hbest : ∀ b ∈ Icc a B, ∀ θ ∈ Icc lo hi, G (b, θ) ≤ G (b, t b)) :
    ∃ C, 0 ≤ C ∧ ∀ m ∈ Icc a B, ∀ b ∈ Icc a B,
      |G (b, t b) - (G (m, t m) + inShape G (m, t m) * (b - m))| ≤ C / 2 * (b - m) ^ 2 := by
  have hG' : ContDiffOn ℝ ((1 : ℕ) + 1) G O := by simpa [one_add_one_eq_two] using hG
  have hS : ContDiffOn ℝ 1 (inShape G) O := by simpa using inShape_smooth hO hG'
  have hR : ContDiffOn ℝ 1 (inRate G) O := by simpa using inRate_smooth hO hG'
  have hG1 : ContDiffOn ℝ 1 G O := hG.of_le one_le_two
  have cSS : ContinuousOn (inShape (inShape G)) O :=
    (hS.continuousOn_fderiv_of_isOpen hO le_rfl).clm_apply continuousOn_const
  have cRS : ContinuousOn (inShape (inRate G)) O :=
    (hR.continuousOn_fderiv_of_isOpen hO le_rfl).clm_apply continuousOn_const
  have cRR : ContinuousOn (inRate (inRate G)) O :=
    (hR.continuousOn_fderiv_of_isOpen hO le_rfl).clm_apply continuousOn_const
  have compact : IsCompact (Icc a B ×ˢ Icc lo hi) := isCompact_Icc.prod isCompact_Icc
  rcases (Icc a B ×ˢ Icc lo hi).eq_empty_or_nonempty with hE | hne
  · refine ⟨0, le_rfl, fun m hm => ?_⟩
    exact absurd (show (m, t m) ∈ Icc a B ×ˢ Icc lo hi from ⟨hm, ht m hm⟩) (by rw [hE]; exact notMem_empty _)
  obtain ⟨M, hM⟩ := compact.exists_bound_of_continuousOn (cSS.mono hK)
  obtain ⟨T, hT⟩ := compact.exists_bound_of_continuousOn (cRS.mono hK)
  obtain ⟨z₀, hz₀, top⟩ := compact.exists_isMaxOn hne (cRR.mono hK)
  set μ := -inRate (inRate G) z₀
  have hμ : 0 < μ := neg_pos.mpr (hbend z₀ hz₀)
  have hμ' : ∀ z ∈ Icc a B ×ˢ Icc lo hi, inRate (inRate G) z ≤ -μ := fun z hz => by
    simpa [μ] using top hz
  have hM0 : 0 ≤ M := (norm_nonneg _).trans (hM z₀ hz₀)
  refine ⟨M + T ^ 2 / μ, by positivity, fun m hm b hb => ?_⟩
  have hθ := ht m hm
  -- along the line on which the rate of `m` is held
  have line_up := below_parabola (convex_Icc a B) hm hb (fun x hx => hasDeriv_inShape hO hG1 (hK ⟨hx, hθ⟩))
    (fun x hx => hasDeriv_inShape hO hS (hK ⟨hx, hθ⟩)) (fun x hx => (abs_le.mp (hM (x, t m) ⟨hx, hθ⟩)).2)
  have line_down := below_parabola (convex_Icc a B) hm hb (fun x hx => (hasDeriv_inShape hO hG1 (hK ⟨hx, hθ⟩)).neg)
    (fun x hx => (hasDeriv_inShape hO hS (hK ⟨hx, hθ⟩)).neg)
    (K := M) (fun x hx => by have := (abs_le.mp (hM (x, t m) ⟨hx, hθ⟩)).1; linarith)
  simp only [Pi.neg_apply] at line_down
  -- and what a better rate adds
  have hθ' := ht b hb
  have rate_up := below_parabola (convex_Icc lo hi) hθ hθ' (fun x hx => hasDeriv_inRate hO hG1 (hK ⟨hb, hx⟩))
    (fun x hx => hasDeriv_inRate hO hR (hK ⟨hb, hx⟩)) (fun x hx => hμ' (b, x) ⟨hb, hx⟩)
  have first : inRate G (m, t m) * (t b - t m) ≤ 0 := by
    have hmax : IsLocalMaxOn (fun θ => G (m, θ)) (Icc lo hi) (t m) :=
      IsMaxOn.localize fun θ hθ => hbest m hm θ hθ
    have := hmax.hasFDerivWithinAt_nonpos (hasDeriv_inRate hO hG1 (hK ⟨hm, hθ⟩)).hasFDerivAt.hasFDerivWithinAt
      (sub_mem_posTangentConeAt_of_segment_subset ((convex_Icc lo hi).segment_subset hθ hθ'))
    simpa [mul_comm] using this
  have hmove := moves_by (fun x hx => hasDeriv_inShape hO hR (hK ⟨hx, hθ⟩)) (fun x hx => hT (x, t m) ⟨hx, hθ⟩) hm hb
  have adds := adds_little (s := inRate G (b, t m) - inRate G (m, t m)) (d := t b - t m) hμ
  have hsq : (inRate G (b, t m) - inRate G (m, t m)) ^ 2 ≤ T ^ 2 * (b - m) ^ 2 := by
    rw [← sq_abs (inRate G (b, t m) - inRate G (m, t m)), ← sq_abs (b - m), ← mul_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) hmove 2
  have hdiv : (inRate G (b, t m) - inRate G (m, t m)) ^ 2 / (2 * μ) ≤ T ^ 2 / μ / 2 * (b - m) ^ 2 := by
    rw [div_le_iff₀ (by positivity)]
    refine hsq.trans (le_of_eq ?_)
    field_simp
  have hbb := hbest b hb (t m) hθ
  have hpos : 0 ≤ T ^ 2 / μ / 2 * (b - m) ^ 2 := by positivity
  rw [abs_le]
  constructor
  · linarith
  · linarith

end Surpyval.SolvedManyPeaksBend

#print axioms Surpyval.SolvedManyPeaksBend.curve_near_tangent
