import SurpyvalProofs.CountingPeaksKinds
import SurpyvalProofs.TruncatedOther

/-!
# Failures at known ages, in any windows

* `known_strict`: **Theorem 2 (a)** of `docs/proofs/counting_peaks.rst`. The law of an age at a held first number has the density `e ^ (η T(y))` but for a constant under a law `μ` without atoms (on the page `μ` has the density `g`), with `T` one to one on the
  ages that a unit can have. Then the log-likelihood of failures at known ages, each in a window of its own, is strictly concave in `η`.
* `gamma_known`, `beta_known`: the two lines of the page's table that rest on it, a Gamma with a shape below 1 held, and a Beta with one below 1.
-/

open Real Set Filter Topology MeasureTheory
open ProbabilityTheory (integrableExpSet)

namespace Surpyval.CountingPeaksKnown

open CountingPeaksKinds TruncatedTilt TruncatedTiltMembers TruncatedTiltLaws TruncatedOther

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A failure at a known age: its weight, its age, and the window through which it was seen. -/
structure KnownRow (Ω : Type*) where
  n : ℝ
  y : Ω
  F : Set Ω

/-- What such rows add, but for a number that `η` does not change. -/
noncomputable def knownLik (μ : Measure Ω) (T : Ω → ℝ) (rows : List (KnownRow Ω)) (η : ℝ) : ℝ := (rows.map fun row => row.n * (η * T row.y - log (∫ y in row.F, exp (η * T y) ∂μ))).sum

/-- **Theorem 2 (a)** of counting_peaks.rst. -/
theorem known_strict {μ : Measure Ω} [NullSingletonClass μ] {T : Ω → ℝ} {H : Set ℝ} (oH : IsOpen H) (cH : Convex ℝ H) {rows : List (KnownRow Ω)} (hne : rows ≠ [])
    (hr : ∀ row ∈ rows, 0 < row.n ∧ MeasurableSet row.F ∧ μ row.F ≠ 0 ∧ InjOn T row.F ∧ ∀ η ∈ H, IntegrableOn (fun y => exp (η * T y)) row.F μ) : StrictConcaveOn ℝ H (knownLik μ T rows) := by
  -- the slopes of one row
  have one : ∀ row ∈ rows, ∃ d₁ d₂ : ℝ → ℝ, ∀ η ∈ H, HasDerivAt (fun η => row.n * (η * T row.y - log (∫ y in row.F, exp (η * T y) ∂μ))) (d₁ η) η ∧ HasDerivAt d₁ (d₂ η) η ∧ d₂ η < 0 := fun row hm => by
    obtain ⟨hn, mF, hF, inj, hi⟩ := hr row hm
    set ν := μ.restrict row.F with hν
    have there : ∀ η ∈ H, η ∈ interior (integrableExpSet T ν) := fun η hη => mem_interior.mpr ⟨H, fun η' hη' => hi η' hη', oH, hη⟩
    have pos : ∀ η ∈ H, 0 < tiltInt ν T 0 η := fun η hη => tiltInt_pos (there η hη) (by rw [hν, Ne, Measure.restrict_eq_zero]; exact hF)
    refine ⟨fun η => row.n * (T row.y - tiltMean ν T η), fun η => row.n * (0 - tiltVar ν T η), fun η hη => ⟨?_, ?_, ?_⟩⟩
    · have a := (hasDeriv_tiltInt (there η hη) 0).log (pos η hη).ne'
      have b := ((hasDerivAt_id η).mul_const (T row.y)).sub a
      rw [one_mul] at b
      refine (b.const_mul row.n).congr_of_eventuallyEq (Eventually.of_forall fun η' => ?_)
      simp [tiltInt]
    · exact ((hasDerivAt_const η (T row.y)).sub (hasDeriv_tiltMean (there η hη) (pos η hη))).const_mul row.n
    · have := tiltVar_pos (there η hη) (pos η hη) fun c hc => hF ?_
      · nlinarith
      · -- else the window has the mass of one age
        have z : ν {y | T y ≠ c} = 0 := hc
        have sub : {y ∈ row.F | T y = c}.Subsingleton := fun x hx y hy => inj hx.1 hy.1 (hx.2.trans hy.2.symm)
        have s0 : μ {y ∈ row.F | T y = c} = 0 := sub.measure_zero μ
        refine measure_mono_null (t := {y ∈ row.F | T y = c} ∪ {y | T y ≠ c} ∩ row.F) (fun y hy => ?_) (measure_union_null s0 (le_antisymm ((Measure.le_restrict_apply _ _).trans z.le) (zero_le)))
        by_cases h : T y = c
        · exact Or.inl ⟨hy, h⟩
        · exact Or.inr ⟨h, hy⟩
  have all : ∀ rows' : List (KnownRow Ω), (∀ row ∈ rows', row ∈ rows) → ∃ d₁ d₂ : ℝ → ℝ, ∀ η ∈ H, HasDerivAt (knownLik μ T rows') (d₁ η) η ∧ HasDerivAt d₁ (d₂ η) η ∧ d₂ η ≤ 0 ∧ (rows' ≠ [] → d₂ η < 0) := by
    intro rows'
    induction rows' with
    | nil => exact fun _ => ⟨fun _ => 0, fun _ => 0, fun η _ => ⟨(hasDerivAt_const η (0:ℝ)).congr_of_eventuallyEq (Eventually.of_forall fun η => by simp [knownLik]), hasDerivAt_const η 0, le_rfl, by simp⟩⟩
    | cons r rows' ih =>
      intro hsub
      obtain ⟨a₁, a₂, ha⟩ := one r (hsub r List.mem_cons_self)
      obtain ⟨b₁, b₂, hb⟩ := ih fun row h' => hsub row (List.mem_cons_of_mem _ h')
      refine ⟨fun η => a₁ η + b₁ η, fun η => a₂ η + b₂ η, fun η hη => ?_⟩
      obtain ⟨x1, x2, x3⟩ := ha η hη
      obtain ⟨y1, y2, y3, -⟩ := hb η hη
      refine ⟨(x1.add y1).congr_of_eventuallyEq (Eventually.of_forall fun η => by simp [knownLik]), x2.add y2, by linarith, fun _ => by linarith⟩
  obtain ⟨d₁, d₂, hd⟩ := all rows fun _ h => h
  exact GeneralBest.strictConcaveOn_of_derivs cH fun η hη => ⟨(hd η hη).1, (hd η hη).2.1, (hd η hη).2.2.2 hne⟩

/-- For a tilted density on the line, in any one of its numbers. -/
lemma tilt_known {ι : Type*} [Fintype ι] [Nonempty ι] {T : Tilt} (hT : Shape T) {D : ι → LineRow} (hD : ∀ i, (D i).Legal) {at' : ι → ℝ} (known : ∀ i, (D i).seen = .at (at' i)) {θ : ℝ → ℝ × ℝ}
    (hθ : ∀ x, 0 < x → θ x ∈ Inside) {S w : ℝ → ℝ} (hw : Continuous w) (hS : Function.Injective S) (e : ∀ x y, T.psi (θ x) y = w y + x * S y) : StrictConcaveOn ℝ (Ioi 0) fun x => T.lik D (θ x) := by
  have mw : Measurable fun y => ENNReal.ofReal (exp (w y)) := (hw.rexp.measurable).ennreal_ofReal
  set μ : Measure ℝ := volume.withDensity fun y => ENNReal.ofReal (exp (w y)) with hμ
  have fin : ∀ F : Set ℝ, ∀ᵐ y ∂volume.restrict F, ENNReal.ofReal (exp (w y)) < ⊤ := fun F => Eventually.of_forall fun y => ENNReal.ofReal_lt_top
  have ac : volume ≪ μ := withDensity_absolutelyContinuous' mw.aemeasurable (Eventually.of_forall fun y => by simp [exp_pos])
  have : NullSingletonClass μ := ⟨fun y => withDensity_absolutelyContinuous _ _ (measure_singleton y)⟩
  have eq : ∀ x y, (ENNReal.ofReal (exp (w y))).toReal • exp (x * S y) = exp (T.psi (θ x) y) := fun x y => by
    rw [ENNReal.toReal_ofReal (exp_pos _).le, smul_eq_mul, ← exp_add, e]
  have mF : ∀ i, MeasurableSet (stretch (D i).l (D i).r) := fun i => (isOpen_stretch _ _).measurableSet
  have res : ∀ i, μ.restrict (stretch (D i).l (D i).r) = (volume.restrict (stretch (D i).l (D i).r)).withDensity fun y => ENNReal.ofReal (exp (w y)) := fun i => restrict_withDensity (mF i) _
  have int : ∀ i x, ∫ y in stretch (D i).l (D i).r, exp (x * S y) ∂μ = T.mass (θ x) (D i).l (D i).r := fun i x => by
    rw [res, integral_withDensity_eq_integral_toReal_smul mw (fin _)]
    exact integral_congr_ae (Eventually.of_forall fun y => eq x y)
  have lt : ∀ i, (D i).l < (D i).r := fun i => by
    have := (hD i).2; rw [known i] at this; exact this.1.trans_le this.2
  have main := known_strict (μ := μ) (T := S) (H := Ioi 0) isOpen_Ioi (convex_Ioi 0) (rows := Finset.univ.toList.map fun i => (⟨(D i).n, at' i, stretch (D i).l (D i).r⟩ : KnownRow ℝ))
    (by simp [Finset.toList_eq_nil]) fun row hr => by
      obtain ⟨i, -, rfl⟩ := List.mem_map.mp hr
      refine ⟨(hD i).1, mF i, fun h0 => ((isOpen_stretch _ _).measure_pos volume (stretch_nonempty (lt i))).ne' (ac h0), hS.injOn, fun x hx => ?_⟩
      rw [IntegrableOn, res, integrable_withDensity_iff_integrable_smul' mw (fin _)]
      exact (whole hT (hθ x hx) (D i).l (D i).r).congr (Eventually.of_forall fun y => (eq x y).symm)
  have same : ∀ x, T.lik D (θ x) = knownLik μ S (Finset.univ.toList.map fun i => (⟨(D i).n, at' i, stretch (D i).l (D i).r⟩ : KnownRow ℝ)) x + ∑ i, (D i).n * w (at' i) := fun x => by
    unfold knownLik Tilt.lik
    rw [List.map_map, Finset.sum_map_toList, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Function.comp, Tilt.add]
    rw [known i, int, Tilt.seen, log_exp, e]; ring
  rw [show (fun x => T.lik D (θ x)) = _ from funext same]
  exact main.add_const _

/-- **A Gamma with any shape held** (below 1 too): failures at known ages in any windows leave one best rate at most. -/
theorem gamma_known {ι : Type*} [Fintype ι] [Nonempty ι] {D : ι → LineRow} (hD : ∀ i, (D i).Legal) {at' : ι → ℝ} (known : ∀ i, (D i).seen = .at (at' i)) {u : ℝ} (hu : 0 < u) :
    StrictConcaveOn ℝ (Ioi 0) fun v => gamma.lik D (u, v) :=
  tilt_known gammaShape hD known (θ := fun v => (u, v)) (fun v hv => ⟨hu, hv⟩) (w := fun y => u * y) (S := fun y => -exp y) (by fun_prop) (fun x y h => exp_injective (neg_injective h))
    fun v y => by simp only [Tilt.psi, gamma]; ring

/-- **A Beta with any one shape held**: failures at known ages in any windows leave one best value of the other at most. -/
theorem beta_known {ι : Type*} [Fintype ι] [Nonempty ι] {D : ι → LineRow} (hD : ∀ i, (D i).Legal) {at' : ι → ℝ} (known : ∀ i, (D i).seen = .at (at' i)) :
    (∀ v, 0 < v → StrictConcaveOn ℝ (Ioi 0) fun u => TruncatedTilt.beta.lik D (u, v)) ∧ ∀ u, 0 < u → StrictConcaveOn ℝ (Ioi 0) fun v => TruncatedTilt.beta.lik D (u, v) := by
  have up : StrictMono fun y : ℝ => log (1 + exp y) := fun x y h => log_lt_log (by positivity) (by have := exp_lt_exp.mpr h; linarith)
  have cont : Continuous fun y : ℝ => log (1 + exp y) := by fun_prop (disch := intro y; positivity)
  have left : StrictMono fun y : ℝ => y - log (1 + exp y) := fun x y h => by
    have : ∀ y : ℝ, y - log (1 + exp y) = -log (1 + exp (-y)) := fun y => by
      have : 1 + exp (-y) = (1 + exp y) / exp y := by rw [exp_neg]; field_simp; ring
      rw [this, log_div (by positivity) (exp_pos y).ne', log_exp]; ring
    simp only; rw [this, this]; exact neg_lt_neg (up (neg_lt_neg h))
  constructor
  · intro v hv
    exact tilt_known betaShape hD known (θ := fun u => (u, v)) (fun u hu => ⟨hu, hv⟩) (w := fun y => -(v * log (1 + exp y))) (S := fun y => y - log (1 + exp y)) (continuous_const.mul cont).neg left.injective
      fun u y => by simp only [Tilt.psi, TruncatedTilt.beta]; ring
  · intro u hu
    exact tilt_known betaShape hD known (θ := fun v => (u, v)) (fun v hv => ⟨hu, hv⟩) (w := fun y => u * (y - log (1 + exp y))) (S := fun y => -log (1 + exp y)) (continuous_const.mul (continuous_id.sub cont))
      (fun x y h => up.injective (neg_injective h)) fun v y => by simp only [Tilt.psi, TruncatedTilt.beta]; ring

end Surpyval.CountingPeaksKnown

#print axioms Surpyval.CountingPeaksKnown.known_strict
#print axioms Surpyval.CountingPeaksKnown.gamma_known
#print axioms Surpyval.CountingPeaksKnown.beta_known
