import SurpyvalProofs.DegradationPositive

/-!
# Destructive degradation with a Weibull or a LogLogistic response at two times

Theorem 12 (c) of `degradation_joint.rst`: with units broken at two times in all there is one peak at most. In
`(-b log α₁, -b log α₂, b)`, `α₁` and `α₂` the path at the two times, `W` is linear; here the way between two places is the line
in these.
-/

open Set Filter Topology Real

namespace Surpyval.DegradationPositiveTwo

open Surpyval.GeneralBest Surpyval.GeneralLogConcave Surpyval.DegradationBreaks Surpyval.DegradationBreaksBest
open Surpyval.DegradationPositive

variable {ι : Type*} [Fintype ι] {F g ψ : ℝ → ℝ} {φ y : ι → ℝ} {know : ι → Reading}

/-- The path of `θ` at the time `s`. -/
def pathOf (θ : ℝ × ℝ × ℝ) (s : ℝ) : ℝ := θ.1 + θ.2.1 * s

/-- The way from `θ` to `θ'` on which `b` and `b log α` at the times `S` and `R` go evenly: `b`, -/
def wayB (θ θ' : ℝ × ℝ × ℝ) (x : ℝ) : ℝ := (1 - x) * θ.2.2 + x * θ'.2.2

/-- the path at the time `s`, -/
noncomputable def wayA (θ θ' : ℝ × ℝ × ℝ) (s x : ℝ) : ℝ :=
  exp (((1 - x) * (θ.2.2 * log (pathOf θ s)) + x * (θ'.2.2 * log (pathOf θ' s))) / wayB θ θ' x)

/-- and the parameters. -/
noncomputable def way (θ θ' : ℝ × ℝ × ℝ) (S R x : ℝ) : ℝ × ℝ × ℝ :=
  (wayA θ θ' S x - (wayA θ θ' R x - wayA θ θ' S x) / (R - S) * S, (wayA θ θ' R x - wayA θ θ' S x) / (R - S), wayB θ θ' x)

/-- **Theorem 12 (c)** of degradation_joint.rst. With units broken at two times in all, `S` and `R`, and one exact reading at
least, there is one peak at most. -/
theorem positive_two_one_peak (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hy : ∀ i, 0 < y i) (he : ∃ i, know i = .exact)
    {S R : ℝ} (hSR : S ≠ R) (hS : ∃ i, φ i = S) (hR : ∃ i, φ i = R) (h2 : ∀ i, φ i = S ∨ φ i = R) {θ θ' : ℝ × ℝ × ℝ}
    (hθ : θ ∈ Paths φ) (hθ' : θ' ∈ Paths φ) (hp : IsLocalMax (posLik F g φ y know) θ)
    (hp' : IsLocalMax (posLik F g φ y know) θ') : θ = θ' := by
  -- it is enough that a place that is no higher than another is no peak
  suffices key : ∀ θ θ' : ℝ × ℝ × ℝ, θ ∈ Paths φ → θ' ∈ Paths φ → θ ≠ θ' →
      posLik F g φ y know θ ≤ posLik F g φ y know θ' → ¬IsLocalMax (posLik F g φ y know) θ by
    by_contra hne
    rcases le_total (posLik F g φ y know θ) (posLik F g φ y know θ') with hle | hle
    · exact key θ θ' hθ hθ' hne hle hp
    · exact key θ' θ hθ' hθ (Ne.symm hne) hle hp'
  clear hθ hθ' hp hp' θ θ'
  intro θ θ' hθ hθ' hne hle hmax
  obtain ⟨iS, hiS⟩ := hS
  obtain ⟨iR, hiR⟩ := hR
  have posS : 0 < pathOf θ S := by rw [← hiS]; exact hθ.1 iS
  have posR : 0 < pathOf θ R := by rw [← hiR]; exact hθ.1 iR
  have hRS : R - S ≠ 0 := sub_ne_zero.2 (Ne.symm hSR)
  have hB : ∀ x ∈ Icc (0 : ℝ) 1, 0 < wayB θ θ' x := fun x hx =>
    (convex_Ioi (0 : ℝ)) (mem_Ioi.2 hθ.2) (mem_Ioi.2 hθ'.2) (sub_nonneg.2 hx.2) hx.1 (by ring)
  have atRow : ∀ x i, pathAt φ (way θ θ' S R x) i = wayA θ θ' (φ i) x := by
    intro x i
    simp only [pathAt, way]
    rcases h2 i with hi | hi <;> rw [hi]
    · ring
    · field_simp; ring
  have hmem : ∀ x ∈ Icc (0 : ℝ) 1, way θ θ' S R x ∈ Paths φ := fun x hx =>
    ⟨fun i => by rw [atRow]; exact exp_pos _, hB x hx⟩
  -- `W` goes evenly
  have hW : ∀ x ∈ Icc (0 : ℝ) 1, ∀ i, wayB θ θ' x * log (y i / wayA θ θ' (φ i) x)
      = (1 - x) * (θ.2.2 * log (y i / pathAt φ θ i)) + x * (θ'.2.2 * log (y i / pathAt φ θ' i)) := by
    intro x hx i
    have hb := hB x hx
    have hA : 0 < wayA θ θ' (φ i) x := exp_pos _
    rw [log_div (hy i).ne' hA.ne', log_div (hy i).ne' (hθ.1 i).ne', log_div (hy i).ne' (hθ'.1 i).ne']
    unfold wayA
    rw [log_exp, mul_sub, mul_div_cancel₀ _ hb.ne']
    have e1 : pathOf θ (φ i) = pathAt φ θ i := rfl
    have e2 : pathOf θ' (φ i) = pathAt φ θ' i := rfl
    rw [e1, e2]
    unfold wayB
    ring
  -- some `W` differs, or `b`
  have hdiff : θ.2.2 ≠ θ'.2.2 ∨ ∃ i, θ.2.2 * log (y i / pathAt φ θ i) ≠ θ'.2.2 * log (y i / pathAt φ θ' i) := by
    by_contra hcon
    push Not at hcon
    obtain ⟨hb, hall⟩ := hcon
    have same : ∀ i, pathAt φ θ i = pathAt φ θ' i := by
      intro i
      have h3 := hall i
      rw [hb] at h3
      have h4 := mul_left_cancel₀ hθ'.2.ne' h3
      rw [log_div (hy i).ne' (hθ.1 i).ne', log_div (hy i).ne' (hθ'.1 i).ne'] at h4
      exact log_injOn_pos (mem_Ioi.2 (hθ.1 i)) (mem_Ioi.2 (hθ'.1 i)) (by linarith)
    have a1 := same iS
    have a2 := same iR
    simp only [pathAt, hiS, hiR] at a1 a2
    have h5 : (θ.2.1 - θ'.2.1) * (R - S) = 0 := by linarith
    have h6 : θ.2.1 = θ'.2.1 := sub_eq_zero.1 ((mul_eq_zero.1 h5).resolve_right hRS)
    have h7 : θ.1 = θ'.1 := by rw [h6] at a1; linarith
    exact hne (Prod.ext h7 (Prod.ext h6 hb))
  -- so the likelihood is higher on the way
  have hup : ∀ x ∈ Ioo (0 : ℝ) 1, posLik F g φ y know θ < posLik F g φ y know (way θ θ' S R x) := by
    intro x hx
    have hx' : x ∈ Icc (0 : ℝ) 1 := ⟨hx.1.le, hx.2.le⟩
    have h1x : 0 < 1 - x := sub_pos.2 hx.2
    have each : ∀ i, (1 - x) * rowLik F g (y i) (pathAt φ θ i) θ.2.2 (know i)
        + x * rowLik F g (y i) (pathAt φ θ' i) θ'.2.2 (know i)
        ≤ rowLik F g (y i) (pathAt φ (way θ θ' S R x) i) (way θ θ' S R x).2.2 (know i) ∧
        ((θ.2.2 ≠ θ'.2.2 ∧ know i = .exact) ∨ θ.2.2 * log (y i / pathAt φ θ i) ≠ θ'.2.2 * log (y i / pathAt φ θ' i) →
          (1 - x) * rowLik F g (y i) (pathAt φ θ i) θ.2.2 (know i)
            + x * rowLik F g (y i) (pathAt φ θ' i) θ'.2.2 (know i)
            < rowLik F g (y i) (pathAt φ (way θ θ' S R x) i) (way θ θ' S R x).2.2 (know i)) := by
      intro i
      have hb := hB x hx'
      rw [atRow, show (way θ θ' S R x).2.2 = wayB θ θ' x from rfl, rowLik_eq h (hy i) hb, rowLik_eq h (hy i) hθ.2,
        rowLik_eq h (hy i) hθ'.2, hW x hx' i]
      have c1 := (part_concave h hs (know i)).concaveOn.2 (mem_univ (θ.2.2 * log (y i / pathAt φ θ i)))
        (mem_univ (θ'.2.2 * log (y i / pathAt φ θ' i))) h1x.le hx.1.le (by ring)
      have c2 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hθ.2) (mem_Ioi.2 hθ'.2) h1x.le hx.1.le (by ring)
      simp only [smul_eq_mul] at c1 c2
      have c2 : (1 - x) * log θ.2.2 + x * log θ'.2.2 ≤ log (wayB θ θ' x) := c2
      constructor
      · split_ifs <;> linarith
      · rintro (⟨hb', hk⟩ | hw)
        · have c3 := strictConcaveOn_log_Ioi.2 (mem_Ioi.2 hθ.2) (mem_Ioi.2 hθ'.2) hb' h1x hx.1 (by ring)
          simp only [smul_eq_mul] at c3
          have c3 : (1 - x) * log θ.2.2 + x * log θ'.2.2 < log (wayB θ θ' x) := c3
          simp only [hk, ite_true] at c1 ⊢
          linarith
        · have c3 := (part_concave h hs (know i)).2 (mem_univ _) (mem_univ _) hw h1x hx.1 (by ring)
          simp only [smul_eq_mul] at c3
          split_ifs <;> linarith
    have hsum : (1 - x) * posLik F g φ y know θ + x * posLik F g φ y know θ' < posLik F g φ y know (way θ θ' S R x) := by
      unfold posLik
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_lt_sum (fun i _ => (each i).1) ?_
      rcases hdiff with hb' | ⟨i, hi⟩
      · obtain ⟨i, hi⟩ := he
        exact ⟨i, Finset.mem_univ i, (each i).2 (Or.inl ⟨hb', hi⟩)⟩
      · exact ⟨i, Finset.mem_univ i, (each i).2 (Or.inr hi)⟩
    nlinarith [mul_le_mul_of_nonneg_left hle hx.1.le]
  -- and the way starts at `θ`
  have hstart : ∀ s, 0 < pathOf θ s → wayA θ θ' s 0 = pathOf θ s := fun s hs' => by
    unfold wayA wayB
    have hb0 := hθ.2.ne'
    rw [sub_zero, one_mul, zero_mul, add_zero, one_mul, zero_mul, add_zero, mul_div_cancel_left₀ _ hb0, exp_log hs']
  have h0 : way θ θ' S R 0 = θ := by
    unfold way
    rw [hstart S posS, hstart R posR]
    refine Prod.ext ?_ (Prod.ext ?_ ?_)
    · simp only [pathOf]; field_simp; ring
    · simp only [pathOf]; field_simp; ring
    · simp [wayB]
  have hcA : ∀ s, ContinuousAt (wayA θ θ' s) 0 := fun s => by
    have c1 : ∀ p q : ℝ, ContinuousAt (fun x : ℝ => (1 - x) * p + x * q) 0 := fun p q => by fun_prop
    unfold wayA
    refine ContinuousAt.rexp (ContinuousAt.div (c1 _ _) (c1 _ _) ?_)
    show (1 - (0 : ℝ)) * θ.2.2 + 0 * θ'.2.2 ≠ 0
    simpa using hθ.2.ne'
  have hcont : ContinuousAt (way θ θ' S R) 0 := by
    have a := hcA S
    have b := hcA R
    have c : ContinuousAt (wayB θ θ') 0 := by unfold wayB; fun_prop
    unfold way
    exact (a.sub (((b.sub a).div_const _).mul_const _)).prodMk (((b.sub a).div_const _).prodMk c)
  have hev : ∀ᶠ x in 𝓝 (0 : ℝ), posLik F g φ y know (way θ θ' S R x) ≤ posLik F g φ y know θ := by
    have hmax' : ∀ᶠ w in 𝓝 (way θ θ' S R 0), posLik F g φ y know w ≤ posLik F g φ y know θ := by rw [h0]; exact hmax
    exact hcont.eventually hmax'
  obtain ⟨x, hx1, hx2⟩ := ((hev.filter_mono nhdsWithin_le_nhds).and (Ioo_mem_nhdsGT (zero_lt_one' ℝ))).exists
  exact absurd (hup x hx2) (not_lt.2 hx1)

end Surpyval.DegradationPositiveTwo

#print axioms Surpyval.DegradationPositiveTwo.positive_two_one_peak
