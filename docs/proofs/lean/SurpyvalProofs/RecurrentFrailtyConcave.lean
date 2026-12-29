import SurpyvalProofs.RecurrentFrailtyData
import SurpyvalProofs.FrailtyConcave
import SurpyvalProofs.GeneralBest

/-!
# Recurrent events with a frailty: one peak at a given variance

Lemma 2 and Theorem 6 of `recurrent_frailty.rst`, for the gamma, the log-normal and the inverse
Gaussian frailty: at a given variance what a cluster adds is strictly concave in the log of its
integrated intensity, and the log-likelihood is strictly concave in the parameters.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyCeiling Surpyval.FrailtyConcave
open Surpyval.RecurrentFrailtyData

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyConcave

/-! ## Lemma 2 -/

/-- What the three laws share: at each `θ ≥ 0` they are laws of a frailty, and the log of what a cluster
adds is strictly concave in the log of its integrated intensity. -/
structure Bent (law : ℝ → Measure ℝ) : Prop where
  frailty : ∀ θ, 0 ≤ θ → IsFrailty (law θ)
  concave : ∀ θ, 0 ≤ θ → ∀ n : ℕ, StrictConcaveOn ℝ univ fun l => psi (law θ) n (exp l)

/-- One atom with the log-hazard `φ`, and `n` failures there. -/
def one (n : ℕ) : FrailtyDefinitions.Data Unit Unit Unit (Fin n) where
  y _ _ := 1
  o _ := 0
  group _ := ()
  «at» _ := ()
  shape _ := none

lemma one_hazard (n : ℕ) (φ : Unit → ℝ) : (one n).hazard φ () = exp (φ ()) := by
  simp [FrailtyDefinitions.Data.hazard, FrailtyDefinitions.Data.atom, one, dotProduct]

lemma one_count (n : ℕ) : (one n).count () = n := by
  simp [FrailtyDefinitions.Data.count, one]

lemma concave_of_mixes {law : ℝ → Measure ℝ} {A : ℝ → ℝ} {r q : ℝ → ℝ} (hM : Mixes law A r q)
    (hB : Bends r q) (h0 : law 0 = Measure.dirac 1) {θ : ℝ} (hθ : 0 ≤ θ) (n : ℕ) :
    StrictConcaveOn ℝ univ fun l => psi (law θ) n (exp l) := by
  refine ⟨convex_univ, fun x _ y _ hxy a b ha hb hab => ?_⟩
  have := (psi_mean (one n) hM hB h0 hθ (φ₁ := fun _ => x) (φ₂ := fun _ => y) () ha hb hab).2
    ⟨(), rfl, by simpa [one, dotProduct] using hxy⟩
  simp only [one_hazard, one_count] at this
  simpa [smul_eq_mul] using this

/-- **Lemma 2, gamma**, of recurrent_frailty.rst, with `Bent` as its statement. -/
theorem recurrent_gamma_bent : Bent gammaLaw :=
  ⟨fun _ h => gammaLaw_isFrailty h, fun _ h n => concave_of_mixes gamma_mixes gamma_bends gammaLaw_zero h n⟩

/-- **Lemma 2, log-normal**, of recurrent_frailty.rst. -/
theorem recurrent_lognormal_bent : Bent lognormalLaw :=
  ⟨fun θ _ => lognormalLaw_isFrailty θ,
    fun _ h n => concave_of_mixes lognormal_mixes lognormal_bends lognormalLaw_zero h n⟩

/-- **Lemma 2, inverse Gaussian**, of recurrent_frailty.rst. -/
theorem recurrent_invGauss_bent : Bent invGaussLaw :=
  ⟨fun _ h => FrailtyInvGauss.invGaussLaw_isFrailty h,
    fun _ h n => concave_of_mixes invGauss_mixes invGauss_bends invGaussLaw_zero h n⟩

lemma psi_falls {μ : Measure ℝ} (hμ : IsFrailty μ) (n : ℕ) : StrictAnti fun l => psi μ n (exp l) :=
  fun _ _ h => hμ.psi_lt n (exp_pos _) (exp_lt_exp.2 h)

/-! ## Theorem 6 -/

variable {E ι γ F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ] (d : Watch E ι γ F)

/-- Two functions, one below the other but for one point, have different integrals over a window. -/
lemma integral_lt_window (i : ι) {f g : ℝ → ℝ} (hf : IntegrableOn f (d.stretch i))
    (hg : IntegrableOn g (d.stretch i)) (hle : ∀ v, f v ≤ g v) {α β v₀ : ℝ} (hv₀ : α + β * v₀ ≠ 0)
    (hlt : ∀ v, α + β * v ≠ 0 → f v < g v) : ∫ v in d.stretch i, f v < ∫ v in d.stretch i, g v := by
  rw [← sub_pos, ← integral_sub hg hf]
  refine (integral_pos_iff_support_of_nonneg_ae (ae_of_all _ fun v => by simpa using hle v)
    (hg.sub hf)).2 ?_
  have hsub : {v : ℝ | α + β * v = 0}.Subsingleton := by
    intro v hv v' hv'
    by_contra hvv
    have hv : α + β * v = 0 := hv
    have hv' : α + β * v' = 0 := hv'
    have h1 : β * (v - v') = 0 := by linarith
    have h2 : β = 0 := (mul_eq_zero.1 h1).resolve_right (sub_ne_zero.2 hvv)
    apply hv₀
    rw [h2] at hv ⊢
    linarith
  rw [Measure.restrict_apply' (stretch_measurable d i)]
  refine lt_of_lt_of_le (pos_iff_ne_zero.2 ?_) (measure_mono (s := d.stretch i \
    {v | α + β * v = 0}) fun v hv => ⟨?_, hv.1⟩)
  · rw [measure_sdiff_null (hsub.finite.measure_zero _)]; exact stretch_ne_null d i
  · rw [Function.mem_support, Pi.sub_apply, sub_ne_zero]
    exact (hlt v hv.2).ne'

/-- Where two points give a window intensities that are not in the ratio of the cluster's integrated
intensities, the log of the cluster's integrated intensity is strictly convex between them. -/
lemma log_area_strict {φ φ' : E} (hφ : φ ∈ d.range) (hφ' : φ' ∈ d.range) {i : ι} {v₀ : ℝ}
    (hne : d.lin φ i v₀ - log (d.area φ (d.group i)) ≠
      d.lin φ' i v₀ - log (d.area φ' (d.group i))) {s t : ℝ} (hs : 0 < s) (ht : 0 < t) (hst : s + t = 1) :
    log (d.area (s • φ + t • φ') (d.group i)) <
      s * log (d.area φ (d.group i)) + t * log (d.area φ' (d.group i)) := by
  have hm := range_convex d hφ hφ' hs.le ht.le hst
  have hA := area_pos_of_window d hφ i
  have hA' := area_pos_of_window d hφ' i
  have hAm := area_pos_of_window d hm i
  set A := d.area φ (d.group i) with hAdef
  set A' := d.area φ' (d.group i) with hAdef'
  set c := s * log A + t * log A' with hc
  have point : ∀ j v, exp (-c) * exp (d.lin (s • φ + t • φ') j v) =
      exp (s * (d.lin φ j v - log A) + t * (d.lin φ' j v - log A')) := fun j v => by
    rw [← exp_add, lin_add, lin_smul, lin_smul, hc]; ring_nf
  have right : ∀ j v, s * exp (d.lin φ j v - log A) + t * exp (d.lin φ' j v - log A') =
      s / A * exp (d.lin φ j v) + t / A' * exp (d.lin φ' j v) := fun j v => by
    rw [exp_sub, exp_sub, exp_log hA, exp_log hA']; ring
  have ple : ∀ j v, exp (-c) * exp (d.lin (s • φ + t • φ') j v) ≤
      s / A * exp (d.lin φ j v) + t / A' * exp (d.lin φ' j v) := fun j v => by
    rw [point, ← right]
    simpa [smul_eq_mul] using convexOn_exp.2 (mem_univ (d.lin φ j v - log A))
      (mem_univ (d.lin φ' j v - log A')) hs.le ht.le hst
  have i1 := fun j => (piece_integrable d hφ j).const_mul (s / A)
  have i2 := fun j => (piece_integrable d hφ' j).const_mul (t / A')
  have i3 := fun j => (piece_integrable d hm j).const_mul (exp (-c))
  have split : ∀ j, ∫ v in d.stretch j, (s / A * exp (d.lin φ j v) + t / A' * exp (d.lin φ' j v)) =
      s / A * d.piece φ j + t / A' * d.piece φ' j := fun j => by
    rw [integral_add (i1 j) (i2 j), integral_const_mul, integral_const_mul]; rfl
  have left : ∀ j, ∫ v in d.stretch j, exp (-c) * exp (d.lin (s • φ + t • φ') j v) =
      exp (-c) * d.piece (s • φ + t • φ') j := fun j => by rw [integral_const_mul]; rfl
  have hwin : ∀ j, exp (-c) * d.piece (s • φ + t • φ') j ≤
      s / A * d.piece φ j + t / A' * d.piece φ' j := fun j => by
    rw [← left, ← split]
    exact integral_mono (i3 j) ((i1 j).add (i2 j)) (ple j)
  have hone : exp (-c) * d.piece (s • φ + t • φ') i < s / A * d.piece φ i + t / A' * d.piece φ' i := by
    rw [← left, ← split]
    refine integral_lt_window d i (i3 i) ((i1 i).add (i2 i)) (ple i)
      (α := d.level i φ - log A - (d.level i φ' - log A')) (β := d.slope i φ - d.slope i φ') (v₀ := v₀)
      (fun h => hne ?_) fun v hv => ?_
    · unfold Watch.lin; linarith
    · rw [point, ← right]
      have hd : d.lin φ i v - log A ≠ d.lin φ' i v - log A' := fun h => hv (by
        unfold Watch.lin at h; linarith)
      simpa [smul_eq_mul] using strictConvexOn_exp.2 (mem_univ _) (mem_univ _) hd hs ht hst
  have hsum : exp (-c) * d.area (s • φ + t • φ') (d.group i) < 1 := by
    calc _ = ∑ j with d.group j = d.group i, exp (-c) * d.piece (s • φ + t • φ') j := by
          rw [Watch.area, Finset.mul_sum]
      _ < ∑ j with d.group j = d.group i, (s / A * d.piece φ j + t / A' * d.piece φ' j) :=
          Finset.sum_lt_sum (fun j _ => hwin j) ⟨i, by simp, hone⟩
      _ = s / A * A + t / A' * A' := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]; rfl
      _ = 1 := by field_simp; exact hst
  have : d.area (s • φ + t • φ') (d.group i) < exp c := by
    rw [exp_neg, inv_mul_lt_iff₀ (exp_pos _)] at hsum; linarith
  simpa using (log_lt_log hAm this).trans_eq (log_exp c)

/-- **Lemma 2, end, and Theorem 6, second half,** of recurrent_frailty.rst. At a given variance the
log-likelihood is strictly concave in the parameters. -/
theorem recurrent_strictly_concave {law : ℝ → Measure ℝ} (hl : Bent law) (hs : d.Spans) {θ : ℝ} (hθ : 0 ≤ θ) :
    StrictConcaveOn ℝ d.range fun φ => d.logLik φ (law θ) := by
  have hμ := hl.frailty θ hθ
  refine ⟨range_convex d, fun φ hφ φ' hφ' hne s t hs' ht hst => ?_⟩
  have hm := range_convex d hφ hφ' hs'.le ht.le hst
  have hev : d.events (s • φ + t • φ') = s * d.events φ + t * d.events φ' := by
    unfold Watch.events
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun f _ => by rw [lin_add, lin_smul, lin_smul]
  have hterm : ∀ g, s * psi (law θ) (d.count g) (d.area φ g) + t * psi (law θ) (d.count g) (d.area φ' g) ≤
      psi (law θ) (d.count g) (d.area (s • φ + t • φ') g) := by
    intro g
    rcases area_pos_or d g with hp | ⟨-, h0⟩
    · have h1 := (hl.concave θ hθ (d.count g)).concaveOn.2 (mem_univ (log (d.area φ g)))
        (mem_univ (log (d.area φ' g))) hs'.le ht.le hst
      have h2 := (psi_falls hμ (d.count g)).antitone
        ((recurrent_log_area_convex d g).2 hφ hφ' hs'.le ht.le hst)
      simp only [smul_eq_mul, exp_log (hp _ hφ), exp_log (hp _ hφ'), exp_log (hp _ hm)] at h1 h2
      exact h1.trans h2
    · rw [h0, h0, h0, ← add_mul, hst, one_mul]
  -- a cluster that tells the two points apart
  obtain ⟨i, v₀, hv₀, hi⟩ : ∃ i, ∃ v ∈ d.stretch i, d.lin (φ - φ') i v ≠ 0 := by
    by_contra h
    push Not at h
    exact hne (sub_eq_zero.1 (hs _ h))
  have hsub : d.lin φ i v₀ - d.lin φ' i v₀ ≠ 0 := by
    have := lin_add d φ' (φ - φ') i v₀
    rw [add_sub_cancel] at this
    rwa [this, add_sub_cancel_left]
  have hstrict : s * psi (law θ) (d.count (d.group i)) (d.area φ (d.group i)) +
      t * psi (law θ) (d.count (d.group i)) (d.area φ' (d.group i)) <
      psi (law θ) (d.count (d.group i)) (d.area (s • φ + t • φ') (d.group i)) := by
    have p1 := area_pos_of_window d hφ i
    have p2 := area_pos_of_window d hφ' i
    have p3 := area_pos_of_window d hm i
    by_cases hl' : log (d.area φ (d.group i)) = log (d.area φ' (d.group i))
    · have h1 := (hl.concave θ hθ (d.count (d.group i))).concaveOn.2 (mem_univ (log (d.area φ (d.group i))))
        (mem_univ (log (d.area φ' (d.group i)))) hs'.le ht.le hst
      have h2 := psi_falls hμ (d.count (d.group i)) (log_area_strict d hφ hφ'
        (by rw [hl']; intro h; exact hsub (by linarith)) hs' ht hst)
      simp only [smul_eq_mul, exp_log p1, exp_log p2, exp_log p3] at h1 h2
      exact h1.trans_lt h2
    · have h1 := (hl.concave θ hθ (d.count (d.group i))).2 (mem_univ (log (d.area φ (d.group i))))
        (mem_univ (log (d.area φ' (d.group i)))) hl' hs' ht hst
      have h2 := (psi_falls hμ (d.count (d.group i))).antitone
        ((recurrent_log_area_convex d (d.group i)).2 hφ hφ' hs'.le ht.le hst)
      simp only [smul_eq_mul, exp_log p1, exp_log p2, exp_log p3] at h1 h2
      exact h1.trans_le h2
  have hsum := Finset.sum_lt_sum (fun g (_ : g ∈ Finset.univ) => hterm g) ⟨d.group i, Finset.mem_univ _, hstrict⟩
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at hsum
  simp only [Watch.logLik, smul_eq_mul, hev]
  linarith

lemma best_of_flat {S : Set E} {f : E → ℝ} (hf : ConcaveOn ℝ S f) {x : E} (hx : x ∈ S)
    (h0 : HasFDerivAt f (0 : E →L[ℝ] ℝ) x ∨ IsLocalMax f x) : ∀ y ∈ S, f y ≤ f x := by
  intro y hy
  rcases h0 with h0 | h0
  · have h2 : HasDerivAt (fun t : ℝ => x + t • (y - x)) ((1 : ℝ) • (y - x)) 0 :=
      ((hasDerivAt_id' (0 : ℝ)).smul_const (y - x)).const_add x
    have hx0 : x = x + (0 : ℝ) • (y - x) := by rw [zero_smul, add_zero]
    have h1 := HasFDerivAt.comp_hasDerivAt_of_eq (0 : ℝ) h0 h2 hx0
    have h4 : HasDerivAt (fun t : ℝ => f (x + t • (y - x))) 0 0 := h1
    have h5 := GeneralBest.le_tangent hf hx hy h4
    linarith
  · exact (IsMaxOn.of_isLocalMaxOn_of_concaveOn hx (h0.isLocalMaxOn _) hf) hy

/-- **Theorem 6, "one best and no other flat point"**, of recurrent_frailty.rst. At a given variance no
two points are both best, and a point where the slope in the parameters is 0 is higher than every other.
(That there is a best one is Lemma 4.) -/
theorem recurrent_one_peak {law : ℝ → Measure ℝ} (hl : Bent law) (hs : d.Spans) {θ : ℝ} (hθ : 0 ≤ θ)
    {φ : E} (hφ : φ ∈ d.range) (h0 : HasFDerivAt (fun φ => d.logLik φ (law θ)) (0 : E →L[ℝ] ℝ) φ ∨
      IsLocalMax (fun φ => d.logLik φ (law θ)) φ) {φ' : E} (hφ' : φ' ∈ d.range) (hne : φ' ≠ φ) :
    d.logLik φ' (law θ) < d.logLik φ (law θ) := by
  have hc := recurrent_strictly_concave d hl hs hθ
  have hbest := best_of_flat hc.concaveOn hφ h0
  have := hc.2 hφ' hφ hne (show (0 : ℝ) < 1 / 2 by norm_num) (show (0 : ℝ) < 1 / 2 by norm_num) (by norm_num)
  have h2 := hbest _ (range_convex d hφ' hφ (show (0 : ℝ) ≤ 1 / 2 by norm_num)
    (show (0 : ℝ) ≤ 1 / 2 by norm_num) (by norm_num))
  simp only [smul_eq_mul] at this
  linarith

end Surpyval.RecurrentFrailtyConcave

#print axioms Surpyval.RecurrentFrailtyConcave.recurrent_gamma_bent
#print axioms Surpyval.RecurrentFrailtyConcave.recurrent_lognormal_bent
#print axioms Surpyval.RecurrentFrailtyConcave.recurrent_invGauss_bent
#print axioms Surpyval.RecurrentFrailtyConcave.recurrent_strictly_concave
#print axioms Surpyval.RecurrentFrailtyConcave.recurrent_one_peak
