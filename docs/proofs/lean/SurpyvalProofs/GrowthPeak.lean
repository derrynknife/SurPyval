import SurpyvalProofs.GrowthOne
import SurpyvalProofs.FirstPageClimb

/-!
# Growth models with one shape: where the slope falls there is one peak

What Theorems 2 and 3 of `docs/proofs/growth.rst` have in common. Let the slope of `P` fall strictly over the shapes. Then a curve is the best exactly if its scale is `N / G` and the slope of `P` is 0 at its shape (`best_iff_flat`), there is one at most, and a climb in `log A` and the shape goes to it from any start that is better than the process at the lower end of the shapes, where that has a finite likelihood (`climb_to_flat`).
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthPeak

open GrowthRates GrowthOne GrowthSpans FirstPageClimb

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {K : Kind} {D : History ι κ σ}

/-- The log-likelihood of the scale `A` and the shape `s`. -/
noncomputable def curveLik (K : Kind) (D : History ι κ σ) (A s : ℝ) : ℝ := growthLik D (K.rate s) A

/-- No curve of the model is higher. -/
def BestCurve (K : Kind) (D : History ι κ σ) (A s : ℝ) : Prop := 0 < A ∧ s ∈ K.shapes ∧ ∀ A' s', 0 < A' → s' ∈ K.shapes → curveLik K D A' s' ≤ curveLik K D A s

/-- Both slopes are 0. -/
def FlatCurve (K : Kind) (D : History ι κ σ) (A s : ℝ) : Prop := HasFDerivAt (fun p : ℝ × ℝ => curveLik K D p.1 p.2) (0 : ℝ × ℝ →L[ℝ] ℝ) (A, s)

/-- The best scale at a shape. -/
noncomputable def bestScale (K : Kind) (D : History ι κ σ) (s : ℝ) : ℝ := D.N / D.G (K.rate s)

lemma shapes_open : IsOpen K.shapes := by cases K <;> first | exact isOpen_univ | exact isOpen_Ioi
lemma shapes_convex : Convex ℝ K.shapes := by cases K <;> first | exact convex_univ | exact convex_Ioi 0

/-- A number that no shape is in. -/
noncomputable def rest (K : Kind) (D : History ι κ σ) : ℝ := ∑ i, D.w i * log (K.h (D.x i)) + D.N * log D.N - D.N

section
variable (h : D.Legal) (ht : Timed K D)
include h ht

lemma curve_le {A s : ℝ} (hA : 0 < A) (hs : Able K D s) : growthLik D (K.rate s) A ≤ prof K D s + rest K D := by
  obtain ⟨e, f⟩ := profile_eq h ht hs
  have hN := h.N_pos
  rw [growth_scale h f hA, e]
  have := log_le_sub_one_of_pos (div_pos (mul_pos hA f.over_all) hN)
  have := mul_nonneg hN.le (show 0 ≤ A * D.G (K.rate s) / D.N - 1 - log (A * D.G (K.rate s) / D.N) by linarith)
  unfold rest; linarith

lemma scale_pos {s : ℝ} (hs : Able K D s) : 0 < bestScale K D s := div_pos h.N_pos (profile_eq h ht hs).2.over_all

lemma curve_top {s : ℝ} (hs : Able K D s) : growthLik D (K.rate s) (bestScale K D s) = prof K D s + rest K D := by
  obtain ⟨e, f⟩ := profile_eq h ht hs
  rw [bestScale, (growth_best_scale h f).1, e]; unfold rest; ring

/-- A best curve is a highest point of `P`, with the scale of Theorem 1. -/
theorem growth_best_iff {A s : ℝ} : BestCurve K D A s ↔ s ∈ K.shapes ∧ A = bestScale K D s ∧ ∀ s' ∈ K.shapes, prof K D s' ≤ prof K D s := by
  constructor
  · rintro ⟨hA, hs, hb⟩
    have f := (profile_eq h ht (Or.inl hs)).2
    have eA : A = bestScale K D s := by
      by_contra hne
      exact absurd (hb _ _ (scale_pos h ht (Or.inl hs)) hs) (not_le.2 ((growth_best_scale h f).2 A hA hne))
    refine ⟨hs, eA, fun s' hs' => ?_⟩
    have := hb _ _ (scale_pos h ht (Or.inl hs')) hs'
    unfold curveLik at this
    rw [eA, curve_top h ht (Or.inl hs), curve_top h ht (Or.inl hs')] at this
    linarith
  · rintro ⟨hs, rfl, hb⟩
    refine ⟨scale_pos h ht (Or.inl hs), hs, fun A' s' hA' hs' => ?_⟩
    unfold curveLik
    rw [curve_top h ht (Or.inl hs)]
    linarith [curve_le h ht hA' (Or.inl hs'), hb s' hs']

/-- A flat place has the scale of Theorem 1 and the slope of `P` 0. -/
theorem flat_gives {A s : ℝ} (hA : 0 < A) (hs : s ∈ K.shapes) (hf : FlatCurve K D A s) : A = bestScale K D s ∧ slopeP K D s = 0 := by
  have hN := h.N_pos
  have G0 : ∀ s ∈ K.shapes, 0 < D.G (K.rate s) := fun s hs => (profile_eq h ht (Or.inl hs)).2.over_all
  -- the slope in the scale
  have d1 : HasDerivAt (fun B => curveLik K D B s) 0 A := by
    have := HasFDerivAt.comp_hasDerivAt (l := fun p : ℝ × ℝ => curveLik K D p.1 p.2) (f := fun B : ℝ => (B, s)) A hf ((hasDerivAt_id A).prodMk (hasDerivAt_const A s))
    exact this
  have d2 : HasDerivAt (fun B => curveLik K D B s) (D.N / A - D.G (K.rate s)) A := by
    have e : (fun B => curveLik K D B s) =ᶠ[𝓝 A] fun B => profile D (K.rate s) + D.N * log D.N - D.N - D.N * (B * D.G (K.rate s) / D.N - 1 - log (B * D.G (K.rate s) / D.N)) := by
      filter_upwards [lt_mem_nhds hA] with B hB using growth_scale h (profile_eq h ht (Or.inl hs)).2 hB
    refine HasDerivAt.congr_of_eventuallyEq ?_ e
    have g := G0 s hs
    have i : HasDerivAt (fun B : ℝ => B * D.G (K.rate s) / D.N) (D.G (K.rate s) / D.N) A := (((hasDerivAt_id A).mul_const _).div_const _).congr_deriv (by ring)
    refine ((((i.sub_const 1).sub (i.log (by positivity))).const_mul D.N).const_sub _).congr_deriv ?_
    field_simp; ring
  have eA : A = bestScale K D s := by
    have := d1.unique d2
    have g := G0 s hs
    unfold bestScale; rw [eq_div_iff g.ne']
    have : D.N / A = D.G (K.rate s) := by linarith
    rw [← this]; field_simp
  refine ⟨eA, ?_⟩
  -- the slope in the shape: `ℓ` touches `P` from below there
  have d3 : HasDerivAt (fun t => curveLik K D A t) 0 s := by
    have := HasFDerivAt.comp_hasDerivAt (l := fun p : ℝ × ℝ => curveLik K D p.1 p.2) (f := fun t : ℝ => (A, t)) s hf ((hasDerivAt_const s A).prodMk (hasDerivAt_id s))
    exact this
  have d4 := ((prof_slopes h (Or.inl hs)).1.add_const (rest K D)).sub d3
  have mn : IsLocalMin (fun t => prof K D t + rest K D - curveLik K D A t) s := by
    filter_upwards [shapes_open.mem_nhds hs] with t ht'
    have a := curve_le h ht hA (Or.inl ht')
    have b := curve_top h ht (Or.inl hs)
    rw [← eA] at b
    show prof K D s + rest K D - growthLik D (K.rate s) A ≤ prof K D t + rest K D - growthLik D (K.rate t) A
    linarith
  have := mn.hasDerivAt_eq_zero d4
  linarith

end

/-! ## Where the slope falls -/

section
variable (h : D.Legal) (fall : StrictAntiOn (slopeP K D) K.shapes)
include h fall

lemma prof_cont : ContinuousOn (prof K D) K.shapes := fun _ hs => (prof_slopes h (Or.inl hs)).1.continuousAt.continuousWithinAt

/-- On each side of a flat shape `P` rises to it. -/
lemma two_sides {s0 : ℝ} (h0 : s0 ∈ K.shapes) (z : slopeP K D s0 = 0) : StrictMonoOn (prof K D) (K.shapes ∩ Iic s0) ∧ StrictAntiOn (prof K D) (K.shapes ∩ Ici s0) := by
  constructor
  · refine strictMonoOn_of_deriv_pos (shapes_convex.inter (convex_Iic s0)) ((prof_cont h fall).mono inter_subset_left) fun s hs => ?_
    rw [interior_inter, interior_Iic] at hs
    have m := interior_subset hs.1
    rw [(prof_slopes h (Or.inl m)).1.deriv, ← z]; exact fall m h0 hs.2
  · refine strictAntiOn_of_deriv_neg (shapes_convex.inter (convex_Ici s0)) ((prof_cont h fall).mono inter_subset_left) fun s hs => ?_
    rw [interior_inter, interior_Ici] at hs
    have m := interior_subset hs.1
    rw [(prof_slopes h (Or.inl m)).1.deriv, ← z]; exact fall h0 m hs.2

lemma flat_top {s0 : ℝ} (h0 : s0 ∈ K.shapes) (z : slopeP K D s0 = 0) {s : ℝ} (hs : s ∈ K.shapes) (hne : s ≠ s0) : prof K D s < prof K D s0 := by
  obtain ⟨a, b⟩ := two_sides h fall h0 z
  rcases lt_or_gt_of_ne hne with l | l
  · exact a ⟨hs, l.le⟩ ⟨h0, mem_Iic.2 le_rfl⟩ l
  · exact b ⟨h0, mem_Ici.2 le_rfl⟩ ⟨hs, l.le⟩ l

/-- **The best curves are the flat ones**, and there is one at most. -/
theorem best_iff_flat (ht : Timed K D) {A s : ℝ} : BestCurve K D A s ↔ s ∈ K.shapes ∧ A = bestScale K D s ∧ slopeP K D s = 0 := by
  rw [growth_best_iff h ht]
  constructor
  · rintro ⟨hs, eA, hb⟩
    refine ⟨hs, eA, ?_⟩
    have : IsLocalMax (prof K D) s := by filter_upwards [shapes_open.mem_nhds hs] with t ht using hb t ht
    exact this.hasDerivAt_eq_zero (prof_slopes h (Or.inl hs)).1
  · rintro ⟨hs, eA, z⟩
    refine ⟨hs, eA, fun s' hs' => ?_⟩
    by_cases e : s' = s
    · rw [e]
    · exact (flat_top h fall hs z hs' e).le

theorem growth_one_best (ht : Timed K D) {A s A' s' : ℝ} (hb : BestCurve K D A s) (hb' : BestCurve K D A' s') : A' = A ∧ s' = s := by
  obtain ⟨hs, eA, z⟩ := (best_iff_flat h fall ht).1 hb
  obtain ⟨hs', eA', z'⟩ := (best_iff_flat h fall ht).1 hb'
  have : s' = s := fall.injOn hs' hs (z'.trans z.symm)
  subst this
  exact ⟨eA'.trans eA.symm, rfl⟩

/-- A flat place is the best curve. -/
theorem growth_flat_is_best (ht : Timed K D) {A s : ℝ} (hA : 0 < A) (hs : s ∈ K.shapes) (hf : FlatCurve K D A s) : BestCurve K D A s := by
  obtain ⟨eA, z⟩ := flat_gives h ht hA hs hf
  exact (best_iff_flat h fall ht).2 ⟨hs, eA, z⟩

/-- There is a best curve exactly if the slope is above 0 somewhere and below 0 somewhere. -/
theorem best_iff_turns (ht : Timed K D) : (∃ A s, BestCurve K D A s) ↔ (∃ s ∈ K.shapes, 0 < slopeP K D s) ∧ ∃ s ∈ K.shapes, slopeP K D s < 0 := by
  constructor
  · rintro ⟨A, s, hb⟩
    obtain ⟨hs, -, z⟩ := (best_iff_flat h fall ht).1 hb
    obtain ⟨ε, hε, ball⟩ := Metric.isOpen_iff.1 (shapes_open (K := K)) s hs
    have m1 : s - ε / 2 ∈ K.shapes := ball (by rw [Metric.mem_ball, dist_eq]; rw [abs_lt]; constructor <;> linarith)
    have m2 : s + ε / 2 ∈ K.shapes := ball (by rw [Metric.mem_ball, dist_eq]; rw [abs_lt]; constructor <;> linarith)
    exact ⟨⟨_, m1, by rw [← z]; exact fall m1 hs (by linarith)⟩, ⟨_, m2, by rw [← z]; exact fall hs m2 (by linarith)⟩⟩
  · rintro ⟨⟨s1, h1, p1⟩, ⟨s2, h2, p2⟩⟩
    have cont : ContinuousOn (slopeP K D) K.shapes := fun _ hs => (prof_slopes h (Or.inl hs)).2.continuousAt.continuousWithinAt
    obtain ⟨s, hs, z⟩ := shapes_convex.isPreconnected.intermediate_value₂ h2 h1 cont continuousOn_const p2.le p1.le
    exact ⟨_, s, (best_iff_flat h fall ht).2 ⟨hs, rfl, z⟩⟩

/-- The shapes at which `P` is at least `c` are in a closed stretch of the shapes, if `P` is below `c` near the lower end. -/
lemma level_box {s0 : ℝ} (h0 : s0 ∈ K.shapes) (z : slopeP K D s0 = 0) {c : ℝ} (near : K ≠ .cox → ∀ᶠ s in 𝓝[>] (0:ℝ), prof K D s < c) :
    ∃ p ∈ K.shapes, ∃ q ∈ K.shapes, ∀ s ∈ K.shapes, c ≤ prof K D s → s ∈ Icc p q := by
  -- above
  have up : ∃ q ∈ K.shapes, ∀ s ∈ K.shapes, c ≤ prof K D s → s ≤ q := by
    have m : ∀ s, s0 ≤ s → s ∈ K.shapes := fun s hs => by
      cases K <;> first | trivial | exact lt_of_lt_of_le (show (0:ℝ) < s0 from h0) hs
    have m1 := m (s0 + 1) (by linarith)
    set δ := -slopeP K D (s0 + 1) with hδ
    have d0 : 0 < δ := by have := fall h0 m1 (by linarith); rw [z] at this; linarith
    have line : AntitoneOn (fun s => prof K D s + δ * s) (Ici (s0 + 1)) := by
      refine antitoneOn_of_deriv_nonpos (convex_Ici _) (fun s hs => ?_) (fun s hs => ?_) fun s hs => ?_
      · exact ((prof_slopes h (Or.inl (m s (by have : s0 + 1 ≤ s := hs; linarith)))).1.add ((hasDerivAt_id s).const_mul δ)).continuousAt.continuousWithinAt
      · have hs := interior_subset hs
        exact ((prof_slopes h (Or.inl (m s (by have : s0 + 1 ≤ s := hs; linarith)))).1.add ((hasDerivAt_id s).const_mul δ)).differentiableAt.differentiableWithinAt
      · rw [interior_Ici] at hs
        have hs : s0 + 1 < s := hs
        have ms := m s (by linarith)
        have := ((prof_slopes h (Or.inl ms)).1.add ((hasDerivAt_id s).const_mul δ)).deriv
        have e : deriv (fun s => prof K D s + δ * s) s = slopeP K D s + δ * 1 := this
        rw [e]; have := fall m1 ms hs; linarith
    refine ⟨max (s0 + 1) (s0 + 1 + (prof K D (s0 + 1) - c) / δ), m _ (by have := le_max_left (s0 + 1) (s0 + 1 + (prof K D (s0 + 1) - c) / δ); linarith), fun s hs hc => ?_⟩
    rcases le_or_gt s (s0 + 1) with l | l
    · exact l.trans (le_max_left _ _)
    · refine le_trans ?_ (le_max_right _ _)
      have := line (mem_Ici.2 le_rfl) (mem_Ici.2 l.le) l.le
      simp only at this
      have : (s - (s0 + 1)) * δ ≤ prof K D (s0 + 1) - c := by nlinarith
      have := (le_div_iff₀ d0).2 this
      linarith
  have lo : ∃ p ∈ K.shapes, ∀ s ∈ K.shapes, c ≤ prof K D s → p ≤ s := by
    by_cases hK : K = .cox
    · have m : ∀ s, s ∈ K.shapes := fun s => by rw [hK]; trivial
      set δ := slopeP K D (s0 - 1) with hδ
      have d0 : 0 < δ := by have := fall (m (s0 - 1)) h0 (by linarith); rw [z] at this; exact this
      have line : MonotoneOn (fun s => prof K D s - δ * s) (Iic (s0 - 1)) := by
        refine monotoneOn_of_deriv_nonneg (convex_Iic _) (fun s _ => ?_) (fun s _ => ?_) fun s hs => ?_
        · exact ((prof_slopes h (Or.inl (m s))).1.sub ((hasDerivAt_id s).const_mul δ)).continuousAt.continuousWithinAt
        · exact ((prof_slopes h (Or.inl (m s))).1.sub ((hasDerivAt_id s).const_mul δ)).differentiableAt.differentiableWithinAt
        · rw [interior_Iic] at hs
          have hs : s < s0 - 1 := hs
          have := ((prof_slopes h (Or.inl (m s))).1.sub ((hasDerivAt_id s).const_mul δ)).deriv
          have e : deriv (fun s => prof K D s - δ * s) s = slopeP K D s - δ * 1 := this
          rw [e]; have := fall (m s) (m (s0 - 1)) hs; linarith
      refine ⟨min (s0 - 1) (s0 - 1 - (prof K D (s0 - 1) - c) / δ), m _, fun s hs hc => ?_⟩
      rcases le_or_gt (s0 - 1) s with l | l
      · exact (min_le_left _ _).trans l
      · refine (min_le_right _ _).trans ?_
        have := line (mem_Iic.2 l.le) (mem_Iic.2 le_rfl) l.le
        simp only at this
        have : (s0 - 1 - s) * δ ≤ prof K D (s0 - 1) - c := by nlinarith
        have := (le_div_iff₀ d0).2 this
        linarith
    · obtain ⟨u, hu, hs⟩ := (mem_nhdsGT_iff_exists_Ioo_subset).1 (near hK)
      have hu : 0 < u := hu
      have pos : ∀ s ∈ K.shapes, 0 < s := fun s hs => by cases K <;> first | exact hs | exact absurd rfl hK
      have m : u ∈ K.shapes := by cases K <;> first | exact hu | exact absurd rfl hK
      refine ⟨u, m, fun s hs' hc => ?_⟩
      by_contra l
      push Not at l
      exact absurd (hs ⟨pos s hs', l⟩) (not_lt.2 hc)
  obtain ⟨p, hp, h1⟩ := lo
  obtain ⟨q, hq, h2⟩ := up
  exact ⟨p, hp, q, hq, fun s hs hc => ⟨h1 s hs hc, h2 s hs hc⟩⟩

end

/-! ## A climb -/

/-- The log of the scale and the shape. -/
abbrev Pl := EuclideanSpace ℝ (_root_.Fin 2)

/-- The places of the model, and the log-likelihood there. -/
def Places (K : Kind) : Set Pl := {v | v 1 ∈ K.shapes}
noncomputable def lik2 (K : Kind) (D : History ι κ σ) (v : Pl) : ℝ := curveLik K D (exp (v 0)) (v 1)

lemma places_open : IsOpen (Places K) := shapes_open.preimage (by fun_prop)

section
variable (h : D.Legal) (ht : Timed K D)
include h ht

lemma lik2_eq {v : Pl} (hv : v ∈ Places K) : lik2 K D v = ∑ i, D.w i * log (K.h (D.x i)) + D.N * v 0 + v 1 * Zx K D + ∑ k, D.n k * lI K D k (v 1) - exp (v 0 + lW K D (v 1)) := by
  have hs : Able K D (v 1) := Or.inl hv
  obtain ⟨e, f⟩ := profile_eq h ht hs
  have hN := h.N_pos
  have eG : D.G (K.rate (v 1)) = exp (lW K D (v 1)) := by
    unfold lW GrowthMeans.lg
    rw [exp_log (GrowthMeans.it_pos (Wm_ne h) (dm_W h hs)), it_W h hs]
    exact Finset.sum_congr rfl fun j _ => rate_span (h.watch j) (hs.imp_right fun g hK => g hK j)
  unfold lik2 curveLik
  rw [growth_scale h f (exp_pos _), e, log_div (mul_pos (exp_pos _) f.over_all).ne' hN.ne', log_mul (exp_pos _).ne' f.over_all.ne', log_exp, exp_add, ← eG]
  unfold prof
  rw [show log (D.G (K.rate (v 1))) = lW K D (v 1) by rw [eG, log_exp]]
  field_simp; ring

lemma lik2_smooth : ContDiffOn ℝ 2 (lik2 K D) (Places K) := by
  have e : EqOn (lik2 K D) (fun v => ∑ i, D.w i * log (K.h (D.x i)) + D.N * v 0 + v 1 * Zx K D + ∑ k, D.n k * lI K D k (v 1) - exp (v 0 + lW K D (v 1))) (Places K) := fun v hv => lik2_eq h ht hv
  refine ContDiffOn.congr (fun v hv => ContDiffAt.contDiffWithinAt ?_) e
  have hs : Able K D (v 1) := Or.inl hv
  have c0 : ContDiffAt ℝ 2 (fun v : Pl => v 0) v := by fun_prop
  have c1 : ContDiffAt ℝ 2 (fun v : Pl => v 1) v := by fun_prop
  have ck : ∀ k, ContDiffAt ℝ 2 (fun v : Pl => lI K D k (v 1)) v := fun k =>
    ContDiffAt.comp (g := lI K D k) (f := fun v : Pl => v 1) v (ProbabilityTheory.analyticAt_cgf (dm_of (h.cell k) (able_cell h hs k))).contDiffAt c1
  have cW : ContDiffAt ℝ 2 (fun v : Pl => lW K D (v 1)) v := ContDiffAt.comp (g := lW K D) (f := fun v : Pl => v 1) v (ProbabilityTheory.analyticAt_cgf (dm_W h hs)).contDiffAt c1
  exact ((((contDiffAt_const.add (contDiffAt_const.mul c0)).add (c1.mul contDiffAt_const)).add (ContDiffAt.sum fun k _ => contDiffAt_const.mul (ck k))).sub (c0.add cW).exp)

/-- The places at least as good as one that is better than the lower end are closed and bounded. -/
lemma level_compact (fall : StrictAntiOn (slopeP K D) K.shapes) {s0 : ℝ} (h0 : s0 ∈ K.shapes) (z : slopeP K D s0 = 0) {c : ℝ} (near : K ≠ .cox → ∀ᶠ s in 𝓝[>] (0:ℝ), prof K D s + rest K D < c) :
    IsCompact {v ∈ Places K | c ≤ lik2 K D v} := by
  have hN := h.N_pos
  have able : ∀ v ∈ Places K, Able K D (v 1) := fun v hv => Or.inl hv
  obtain ⟨p, hp, q, hq, box⟩ := level_box h fall h0 z (c := c - rest K D) (fun hK => by filter_upwards [near hK] with s hs; linarith)
  have sub : Icc p q ⊆ K.shapes := shapes_convex.ordConnected.out hp hq
  have cW : ContinuousOn (lW K D) (Icc p q) := fun s hs => (GrowthMeans.growth_log_slopes (dm_W h (Or.inl (sub hs)))).1.continuousAt.continuousWithinAt
  obtain ⟨B, hB⟩ := isCompact_Icc.exists_bound_of_continuousOn cW
  set M := (prof K D s0 + rest K D - c) / D.N with hM
  -- the scale is between two numbers
  have scale : ∀ v ∈ Places K, c ≤ lik2 K D v → v 0 ∈ Icc (-1 - M - B + log D.N) (log (2 * (M + 1)) + B + log D.N) ∧ v 1 ∈ Icc p q := fun v hv hc => by
    obtain ⟨e, f⟩ := profile_eq h ht (able v hv)
    have g := f.over_all
    have a : lik2 K D v ≤ prof K D (v 1) + rest K D := curve_le h ht (exp_pos _) (able v hv)
    have m1 := box _ hv (by linarith)
    refine ⟨?_, m1⟩
    have t : prof K D (v 1) ≤ prof K D s0 := by
      by_cases e : v 1 = s0
      · rw [e]
      · exact (flat_top h fall h0 z hv e).le
    set ρ := exp (v 0) * D.G (K.rate (v 1)) / D.N with hρ
    have ρ0 : 0 < ρ := div_pos (mul_pos (exp_pos _) g) hN
    have k : lik2 K D v = prof K D (v 1) + rest K D - D.N * (ρ - 1 - log ρ) := by
      unfold lik2 curveLik; rw [growth_scale h f (exp_pos _), e]; unfold rest; ring
    have k2 : ρ - 1 - log ρ ≤ M := by rw [hM, le_div_iff₀ hN]; nlinarith
    have eG : log (D.G (K.rate (v 1))) = lW K D (v 1) := by
      unfold lW GrowthMeans.lg
      rw [it_W h (able v hv)]
      congr 1
      exact Finset.sum_congr rfl fun j _ => rate_span (h.watch j) ((able v hv).imp_right fun g hK => g hK j)
    have lρ : log ρ = v 0 + lW K D (v 1) - log D.N := by
      rw [hρ, log_div (mul_pos (exp_pos _) g).ne' hN.ne', log_mul (exp_pos _).ne' g.ne', log_exp, eG]
    have b := abs_le.1 (hB _ m1)
    have half : log ρ ≤ ρ / 2 := by
      have := log_le_sub_one_of_pos (show 0 < ρ / 2 by positivity)
      rw [log_div ρ0.ne' two_ne_zero] at this
      have := log_two_lt_d9
      linarith
    have ρ1 : ρ ≤ 2 * (M + 1) := by linarith
    have := log_le_log ρ0 ρ1
    constructor <;> linarith [b.1, b.2]
  -- it is closed within a bounded closed set of places
  set C : Set Pl := {v | v 0 ∈ Icc (-1 - M - B + log D.N) (log (2 * (M + 1)) + B + log D.N) ∧ v 1 ∈ Icc p q} with hC
  have cC : IsCompact C := by
    have : C = (fun x : ℝ × ℝ => (!₂[x.1, x.2] : Pl)) '' (Icc (-1 - M - B + log D.N) (log (2 * (M + 1)) + B + log D.N) ×ˢ Icc p q) := by
      ext v
      constructor
      · rintro ⟨a, b⟩; exact ⟨(v 0, v 1), ⟨a, b⟩, by ext i; fin_cases i <;> rfl⟩
      · rintro ⟨x, ⟨a, b⟩, rfl⟩; exact ⟨a, b⟩
    rw [this]
    refine (isCompact_Icc.prod isCompact_Icc).image ?_
    refine ContDiff.continuous (𝕜 := ℝ) (n := 0) ?_
    rw [contDiff_euclidean]
    intro i; fin_cases i
    · exact contDiff_fst
    · exact contDiff_snd
  have e : {v ∈ Places K | c ≤ lik2 K D v} = C ∩ lik2 K D ⁻¹' Ici c := by
    ext v
    constructor
    · rintro ⟨a, b⟩; exact ⟨scale v a b, b⟩
    · rintro ⟨a, b⟩; exact ⟨sub a.2, b⟩
  rw [e]
  have cL : ContinuousOn (lik2 K D) C := (lik2_smooth h ht).continuousOn.mono fun v (hv : v ∈ C) => sub hv.2
  exact cC.of_isClosed_subset (cL.preimage_isClosed_of_isClosed cC.isClosed isClosed_Ici) inter_subset_left

/-- **A climb goes to the flat place**, from any start better than the lower end of the shapes. -/
theorem climb_to_flat (fall : StrictAntiOn (slopeP K D) K.shapes) {s0 : ℝ} (h0 : s0 ∈ K.shapes) (z : slopeP K D s0 = 0) {lo hi : ℝ} (hlo : 0 < lo) {Q : ℕ → Pl →ₗ[ℝ] Pl} {v : ℕ → Pl}
    (hv : IsClimb (Places K) (lik2 K D) lo hi Q v) (hv0 : v 0 ∈ Places K) (near : K ≠ .cox → ∀ᶠ s in 𝓝[>] (0:ℝ), prof K D s + rest K D < lik2 K D (v 0)) :
    Tendsto v atTop (𝓝 !₂[log (bestScale K D s0), s0]) := by
  refine climb_converges places_open (lik2_smooth h ht) hlo hv hv0 (level_compact h ht fall h0 z near) fun y hy hz => ?_
  have dy : HasFDerivAt (lik2 K D) (0 : Pl →L[ℝ] ℝ) y := by
    have := (((lik2_smooth h ht).contDiffAt (places_open.mem_nhds hy)).differentiableAt (by norm_num)).hasFDerivAt
    rwa [hz] at this
  -- it is flat in the scale and the shape
  have fl : FlatCurve K D (exp (y 0)) (y 1) := by
    have d : HasFDerivAt (fun p : ℝ × ℝ => (!₂[log p.1, p.2] : Pl)) (fderiv ℝ (fun p : ℝ × ℝ => (!₂[log p.1, p.2] : Pl)) (exp (y 0), y 1)) (exp (y 0), y 1) := by
      refine DifferentiableAt.hasFDerivAt ?_
      rw [differentiableAt_euclidean]
      intro i; fin_cases i
      · exact (differentiableAt_fst (𝕜 := ℝ) (E := ℝ) (F := ℝ)).log (exp_pos _).ne'
      · exact differentiableAt_snd
    have e0 : (!₂[log (exp (y 0), y 1).1, (exp (y 0), y 1).2] : Pl) = y := by ext i; fin_cases i <;> simp
    have dy' : HasFDerivAt (lik2 K D) (0 : Pl →L[ℝ] ℝ) (!₂[log (exp (y 0), y 1).1, (exp (y 0), y 1).2] : Pl) := by rw [e0]; exact dy
    have := dy'.comp (exp (y 0), y 1) d
    rw [ContinuousLinearMap.zero_comp] at this
    refine this.congr_of_eventuallyEq ?_
    have m : {p : ℝ × ℝ | 0 < p.1} ∈ 𝓝 (exp (y 0), y 1) := (isOpen_lt continuous_const continuous_fst).mem_nhds (exp_pos _)
    filter_upwards [m] with p hp
    show curveLik K D p.1 p.2 = curveLik K D (exp (log p.1)) p.2
    rw [exp_log hp]
  obtain ⟨eA, z'⟩ := flat_gives h ht (exp_pos _) hy fl
  have e1 : y 1 = s0 := fall.injOn hy h0 (z'.trans z.symm)
  ext i; fin_cases i
  · show y 0 = log (bestScale K D s0)
    rw [← e1, ← eA, log_exp]
  · exact e1

end

end Surpyval.GrowthPeak

#print axioms Surpyval.GrowthPeak.best_iff_turns
#print axioms Surpyval.GrowthPeak.climb_to_flat
