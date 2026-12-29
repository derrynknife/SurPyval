import SurpyvalProofs.LateNormal

/-!
# Additive hazards: the data, the model and the log-likelihood

The hazard of a unit is that of a baseline and `β ⬝ᵥ z`, a number that its covariates set: `Additive…PH.fit(x, Z, c, n)` in
SurPyval. This file has what the pages `additive_distributional.rst` and `additive_weibull.rst` share.

* `AddData`: units that failed at a known age or were still running, all watched from the age 0, with weights and covariates.
* `Base`: a baseline, given by its hazard `haz` and its cumulative hazard `cum`.
* `AddData.haz`, `AddData.cum`: the hazard and the cumulative hazard of a unit at its own age, `h_i` and `H_i` of the pages.
* `AddData.logLik`: the log-likelihood, minus `neg_ll` of the package.
* `AddData.InSupport`: no `h_i` and no `H_i` is below 0. Outside of it the package has no likelihood (`nan`).
* `AddData.Finite`: besides, the hazard of each failure is above 0. The pages say that the log-likelihood is minus infinity in the
  support where that fails; Lean's `log 0` is `0`, so the theorems speak of the points at which it is finite.
* `Law`: the six baselines with a place `m` and a spread, `s` one over the spread: `Law.base`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveDefinitions

/-! ## The data -/

/-- The data: unit `i` was seen until the age `x i`, from 0 on. It failed there, or was still running. -/
structure AddData (ι : Type*) (p : ℕ) where
  /-- the ages (`x`) -/
  x : ι → ℝ
  /-- the weights (`n`) -/
  n : ι → ℝ
  /-- the covariates (`Z`) -/
  z : ι → Fin p → ℝ
  /-- the units that failed (`c = 0`); the others were still running (`c = 1`) -/
  failed : Finset ι

variable {ι : Type*} {p : ℕ}

/-- The data make sense: ages and weights above 0, and some unit failed. -/
structure AddData.Legal (D : AddData ι p) : Prop where
  x_pos : ∀ i, 0 < D.x i
  n_pos : ∀ i, 0 < D.n i
  some_failed : D.failed.Nonempty

/-- No combination of the covariates, but the one of zeros, is 0 in every row. -/
def AddData.Independent (D : AddData ι p) : Prop := ∀ β : Fin p → ℝ, (∀ i, β ⬝ᵥ D.z i = 0) → β = 0

/-! ## The model -/

/-- A baseline: its hazard and its cumulative hazard at an age. -/
structure Base where
  haz : ℝ → ℝ
  cum : ℝ → ℝ

/-- The hazard of unit `i` at its age, `h_i`. -/
def AddData.haz (D : AddData ι p) (B : Base) (β : Fin p → ℝ) (i : ι) : ℝ := B.haz (D.x i) + β ⬝ᵥ D.z i

/-- The cumulative hazard of unit `i` at its age, `H_i`. -/
def AddData.cum (D : AddData ι p) (B : Base) (β : Fin p → ℝ) (i : ι) : ℝ := B.cum (D.x i) + D.x i * (β ⬝ᵥ D.z i)

/-- The log-likelihood: the log of the hazard of each failure, less the cumulative hazard of each unit. -/
noncomputable def AddData.logLik [Fintype ι] (D : AddData ι p) (B : Base) (β : Fin p → ℝ) : ℝ :=
  ∑ i ∈ D.failed, D.n i * log (D.haz B β i) - ∑ i, D.n i * D.cum B β i

/-- The support: no hazard and no cumulative hazard is below 0. -/
def AddData.InSupport (D : AddData ι p) (B : Base) (β : Fin p → ℝ) : Prop := ∀ i, 0 ≤ D.haz B β i ∧ 0 ≤ D.cum B β i

/-- The log-likelihood is a number: the point is in the support, and each failure has a hazard above 0. -/
def AddData.Finite (D : AddData ι p) (B : Base) (β : Fin p → ℝ) : Prop :=
  D.InSupport B β ∧ ∀ i ∈ D.failed, 0 < D.haz B β i

/-! ## Baselines of a place and a spread -/

/-- The six baselines that have a place and a spread. -/
inductive Law where
  | weibull | gumbel | logLogistic | logistic | logNormal | normal

namespace Law

/-- The age, or its log for a Weibull, a LogLogistic and a LogNormal. -/
noncomputable def y : Law → ℝ → ℝ
  | weibull, x | logLogistic, x | logNormal, x => log x
  | gumbel, x | logistic, x | normal, x => x

/-- The slope of `y`. -/
noncomputable def J : Law → ℝ → ℝ
  | weibull, x | logLogistic, x | logNormal, x => 1 / x
  | gumbel, _ | logistic, _ | normal, _ => 1

/-- The cumulative hazard of the law with the place 0 and the spread 1. For the normal law it is minus the log of the share of the
bell curve above `z`. -/
noncomputable def G : Law → ℝ → ℝ
  | weibull, z | gumbel, z => exp z
  | logLogistic, z | logistic, z => log (1 + exp z)
  | logNormal, z | normal, z => -log (tailN z / allArea)

/-- Its hazard, the slope of `G`. -/
noncomputable def g : Law → ℝ → ℝ
  | weibull, z | gumbel, z => exp z
  | logLogistic, z | logistic, z => exp z / (1 + exp z)
  | logNormal, z | normal, z => bell z / tailN z

/-- The baseline with the place `m` and the spread `1 / s`. `m` is the log of the scale of a Weibull or a LogLogistic, and `s` its
shape. -/
noncomputable def base (L : Law) (m s : ℝ) : Base where
  haz x := s * L.g (s * (L.y x - m)) * L.J x
  cum x := L.G (s * (L.y x - m))

end Law

variable [Fintype ι]

/-- A best answer: the log-likelihood is a number there, and no higher one is had at any place, spread and coefficients. -/
def IsAddBest (D : AddData ι p) (L : Law) (m s : ℝ) (β : Fin p → ℝ) : Prop :=
  0 < s ∧ D.Finite (L.base m s) β ∧ ∀ m' s' β', 0 < s' → D.Finite (L.base m' s') β' → D.logLik (L.base m' s') β' ≤ D.logLik (L.base m s) β

/-- The log-likelihood has no upper limit. -/
def NoUpperLimit (D : AddData ι p) (L : Law) : Prop :=
  ∀ M : ℝ, ∃ m s β, 0 < s ∧ D.Finite (L.base m s) β ∧ M < D.logLik (L.base m s) β

/-! ## Checks of the definitions -/

/-- Without an upper limit there is no best answer. -/
lemma NoUpperLimit.no_best {D : AddData ι p} {L : Law} (h : NoUpperLimit D L) : ¬ ∃ m s β, IsAddBest D L m s β := by
  rintro ⟨m, s, β, -, -, h1⟩
  obtain ⟨m', s', β', hs, hf, h2⟩ := h (D.logLik (L.base m s) β)
  exact absurd (h1 m' s' β' hs hf) (not_le.mpr h2)

/-- What a failure adds is the log of the density `h e ^ (-H)`. -/
lemma log_density {h H : ℝ} (hh : 0 < h) : log (h * exp (-H)) = log h - H := by
  rw [log_mul hh.ne' (exp_ne_zero _), log_exp]; ring

omit [Fintype ι] in
/-- With all coefficients 0 a unit has the hazard and the cumulative hazard of the baseline. -/
lemma haz_zero (D : AddData ι p) (B : Base) (i : ι) : D.haz B 0 i = B.haz (D.x i) ∧ D.cum B 0 i = B.cum (D.x i) := by
  simp [AddData.haz, AddData.cum]

/-- The chance to live longer than `x` on the Weibull baseline is that of `Definitions.lean`. -/
lemma weibull_surv {alpha beta x : ℝ} (ha : 0 < alpha) (hx : 0 < x) :
    exp (-(Law.weibull.base (log alpha) beta).cum x) = surv alpha beta x := by
  have e : exp (beta * (log x - log alpha)) = (x / alpha) ^ beta := by
    rw [rpow_def_of_pos (by positivity), log_div hx.ne' ha.ne', mul_comm]
  simp only [Law.base, Law.G, Law.y, surv, e]

/-- `G` has the slope `g`. -/
lemma Law.hasDeriv_G (L : Law) (z : ℝ) : HasDerivAt L.G (L.g z) z := by
  have h1 : 0 < 1 + exp z := by positivity
  have hl : HasDerivAt (fun z => log (1 + exp z)) (exp z / (1 + exp z)) z := ((hasDerivAt_exp z).const_add 1).log h1.ne'
  have ha : (0 : ℝ) < allArea := allArea_pos
  have hn : HasDerivAt (fun z => -log (tailN z / allArea)) (bell z / tailN z) z := by
    refine ((((hasDeriv_tailN z).div_const allArea).log (div_pos (tailN_pos z) ha).ne').neg).congr_deriv ?_
    have := (tailN_pos z).ne'
    field_simp
  cases L
  · exact hasDerivAt_exp z
  · exact hasDerivAt_exp z
  · exact hl
  · exact hl
  · exact hn
  · exact hn

/-- `y` has the slope `J` at ages above 0. -/
lemma Law.hasDeriv_y (L : Law) {x : ℝ} (hx : 0 < x) : HasDerivAt L.y (L.J x) x := by
  have hl : HasDerivAt (fun x => log x) (1 / x) x := (hasDerivAt_log hx.ne').congr_deriv (one_div x).symm
  cases L
  · exact hl
  · exact hasDerivAt_id x
  · exact hl
  · exact hasDerivAt_id x
  · exact hl
  · exact hasDerivAt_id x

/-- The hazard of a baseline is the slope of its cumulative hazard. -/
lemma Law.base_haz (L : Law) (m s : ℝ) {x : ℝ} (hx : 0 < x) : HasDerivAt (L.base m s).cum ((L.base m s).haz x) x := by
  have h := (L.hasDeriv_G (s * (L.y x - m))).comp x (((L.hasDeriv_y hx).sub_const m).const_mul s)
  exact h.congr_deriv (by simp only [Law.base]; ring)

end Surpyval.AdditiveDefinitions

#print axioms Surpyval.AdditiveDefinitions.Law.base_haz
#print axioms Surpyval.AdditiveDefinitions.weibull_surv
#print axioms Surpyval.AdditiveDefinitions.NoUpperLimit.no_best
