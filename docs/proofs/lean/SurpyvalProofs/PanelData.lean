import Mathlib

/-!
# What the theorems on panel counts are about

The rows and the likelihood of "Panel counts: the mean function" in `docs/proofs/nonparametric.rst`, to compare with the page. A rival is **any** mean function: 0 at time 0 and never falling.

A row (`Count`) is a number of events between two times, and it is a Poisson count with the mean `weight * (Λ(upto) - Λ(since))`.

* The *likelihood* (`how="MLE"`) has one row for each two inspections of a unit that follow one another, the first from time 0: the events between them.
* The *pseudo-likelihood* (`how="pseudo"`) has one row for each inspection, from time 0: all events until then.
-/

open Set

namespace Surpyval.NP

/-- A number of events between two times, for a unit of a given weight. -/
structure Count where
  since : ℝ
  upto : ℝ
  events : ℕ
  weight : ℝ

structure Count.Legal (r : Count) : Prop where
  since_nonneg : 0 ≤ r.since
  since_lt : r.since < r.upto
  weight_pos : 0 < r.weight

/-- A mean function: 0 at time 0, and never falling. -/
structure IsMean (L : ℝ → ℝ) : Prop where
  zero : L 0 = 0
  mono : MonotoneOn L (Ici 0)

/-- What the mean function gains over a row: the page's `D_r`. -/
def Count.rise (L : ℝ → ℝ) (r : Count) : ℝ := L r.upto - L r.since

/-- The chance of the row: that of `events` for a Poisson count with the mean `weight * rise`. -/
noncomputable def Count.chance (L : ℝ → ℝ) (r : Count) : ℝ :=
  Real.exp (-(r.weight * r.rise L)) * (r.weight * r.rise L) ^ r.events / r.events.factorial

variable {ρ : Type*} [Fintype ρ]

/-- The likelihood. -/
noncomputable def panelLik (C : ρ → Count) (L : ℝ → ℝ) : ℝ := ∏ r, (C r).chance L

/-- `L` is a best mean function: no other makes the rows more likely. -/
def PanelBest (C : ρ → Count) (L : ℝ → ℝ) : Prop := IsMean L ∧ ∀ L', IsMean L' → panelLik C L' ≤ panelLik C L

open Classical in
/-- The page's `G_k`, at a time `t` in the cell: the events of the rows that hold `t`, each over the row's rise. -/
noncomputable def panelGain (C : ρ → Count) (L : ℝ → ℝ) (t : ℝ) : ℝ :=
  ∑ r, if (C r).since < t ∧ t ≤ (C r).upto then (C r).events / (C r).rise L else 0

open Classical in
/-- The page's `R_k`: the weight of the rows that hold `t`. -/
noncomputable def panelRisk (C : ρ → Count) (t : ℝ) : ℝ := ∑ r, if (C r).since < t ∧ t ≤ (C r).upto then (C r).weight else 0

/-- `L` is the isotonic regression of the mean counts `events / weight` at the times `upto`, weighted by `weight`: of all functions that do not fall from one of these times to the next, it
has the least sum of squares. -/
def IsIsotonic (C : ρ → Count) (L : ℝ → ℝ) : Prop :=
  MonotoneOn L (range fun r => (C r).upto) ∧ ∀ y : ℝ → ℝ, MonotoneOn y (range fun r => (C r).upto) →
    ∑ r, (C r).weight * ((C r).events / (C r).weight - L (C r).upto) ^ 2 ≤ ∑ r, (C r).weight * ((C r).events / (C r).weight - y (C r).upto) ^ 2

end Surpyval.NP
