import SurpyvalProofs.PanelData

/-!
# What the theorems on the regression of panel counts are about

"Panel counts: the regression" in `docs/proofs/nonparametric.rst`, Theorems 22 to 25, to compare with the page.

A unit (`Inspected`) has its own inspection times, all above 0, the number of events found at each (since the inspection before it, or since 0 at the first), and its covariates `z`. An answer is a
pair: coefficients `β`, and any mean function `L` (`NP.IsMean`: 0 at time 0, never falling). The unit's mean count by `t` is `exp ⟪β, z⟫ * L t`.

* The *likelihood* (`how = false`, `how="MLE"` in the package) takes the events between two inspections that follow one another as a Poisson count with the mean gained there.
* The *pseudo-likelihood* (`how = true`, `how="pseudo"`) takes all events until each inspection as a Poisson count of its own.
-/

open Set

namespace Surpyval.NonparametricSlopes

open NP

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A unit that was inspected now and then. -/
structure Inspected (E : Type*) where
  /-- its inspection times -/
  visits : Finset ℝ
  /-- the events found at an inspection: those since the one before it -/
  found : ℝ → ℕ
  /-- its covariates -/
  z : E
  some_visit : visits.Nonempty
  visits_pos : ∀ t ∈ visits, 0 < t

/-- The inspection before `t`, or 0 if there is none. -/
noncomputable def Inspected.before (u : Inspected E) (t : ℝ) : ℝ :=
  if h : (u.visits.filter (· < t)).Nonempty then (u.visits.filter (· < t)).max' h else 0

/-- All events found until `t`. -/
noncomputable def Inspected.until (u : Inspected E) (t : ℝ) : ℕ := ∑ s ∈ u.visits.filter (· ≤ t), u.found s

/-- The unit had counted an event by `t`. -/
def Inspected.Counted (u : Inspected E) (t : ℝ) : Prop := ∃ s ∈ u.visits, s ≤ t ∧ 0 < u.found s

variable {ι : Type*} [Fintype ι]

/-- The rows of the units: one for each inspection of each. -/
abbrev Look (U : ι → Inspected E) := Σ i, {t // t ∈ (U i).visits}

/-- The row of an inspection, of the pseudo-likelihood (`how = true`) or of the likelihood. -/
noncomputable def rowOf (how : Bool) (U : ι → Inspected E) (β : E) (r : Look U) : Count where
  since := if how then 0 else (U r.1).before r.2
  upto := r.2
  events := if how then (U r.1).until r.2 else (U r.1).found r.2
  weight := Real.exp (inner ℝ β (U r.1).z)

/-- The likelihood of coefficients and a mean function: the product of the Poisson chances of the rows. -/
noncomputable def slopeLik (how : Bool) (U : ι → Inspected E) (β : E) (L : ℝ → ℝ) : ℝ := panelLik (rowOf how U β) L

/-- A best answer: no other coefficients with any mean function make the counts more likely. -/
def SlopeBest (how : Bool) (U : ι → Inspected E) (β : E) (L : ℝ → ℝ) : Prop :=
  IsMean L ∧ ∀ β' L', IsMean L' → slopeLik how U β' L' ≤ slopeLik how U β L

/-- The direction of Theorem 22: at every inspection time `t`, each unit that had counted an event by `t` has `⟪d, z⟫` at least as high as every unit inspected at `t` or later. -/
def Ahead (U : ι → Inspected E) (d : E) : Prop :=
  d ≠ 0 ∧ ∀ t, (∃ k, t ∈ (U k).visits) → ∀ i j, (U i).Counted t → (∃ s ∈ (U j).visits, t ≤ s) → inner ℝ d (U j).z ≤ inner ℝ d (U i).z

/-- The best answers are a bounded set: the coefficients, and the mean function at every inspection. -/
def BoundedBest (how : Bool) (U : ι → Inspected E) : Prop :=
  ∃ R, ∀ β L, SlopeBest how U β L → ‖β‖ ≤ R ∧ ∀ i, ∀ t ∈ (U i).visits, L t ≤ R

/-- The highest likelihood over all mean functions at given coefficients: the page's `P(β)`, before the logarithm. -/
noncomputable def highest (how : Bool) (U : ι → Inspected E) (β : E) : ℝ := ⨆ L : {L : ℝ → ℝ // IsMean L}, slopeLik how U β L

/-- The inspections at which a unit's mean is subtracted: its last one for the likelihood, each one for the pseudo-likelihood. -/
noncomputable def Inspected.ends (u : Inspected E) (how : Bool) : Finset ℝ := if how then u.visits else {u.visits.max' u.some_visit}

/-- What is counted at such an inspection: all events until then. -/
noncomputable def counts (how : Bool) (U : ι → Inspected E) (v : E) : ℝ := ∑ i, ∑ t ∈ (U i).ends how, ((U i).until t : ℝ) * inner ℝ (U i).z v

/-- The slope of Theorem 24 along `v`: `∑ (N - m) ⟪z, v⟫`, `m` being the means under `L`. -/
noncomputable def slopeAt (how : Bool) (U : ι → Inspected E) (β : E) (L : ℝ → ℝ) (v : E) : ℝ :=
  ∑ i, ∑ t ∈ (U i).ends how, (((U i).until t : ℝ) - Real.exp (inner ℝ β (U i).z) * L t) * inner ℝ (U i).z v

end Surpyval.NonparametricSlopes
