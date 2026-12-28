import Mathlib

/-!
# What the theorems on the Kaplan-Meier estimate are about

The rows, the chance of a row and the likelihood, for **any** distribution: `P` is any probability measure on the ages. This file is the
part to compare with "Exact formulas" in `docs/proofs/nonparametric.rst`; there is one short theorem in it, that the likelihood is what the page says.

* A row (`Watched`) is a failure at a known age, or a unit still running, with a count or weight `n` and the age `entry` after which it was watched
  (`⊥` if from the start, `tl` in SurPyval).
* A failure at the age `x` has the chance `P {x}`, a running unit `P (x, ∞)`. Either is divided by the chance to live past the entry.
* The likelihood is the product of the chances, each to the power `n`. It is a product and not a sum of logs, so a row with the chance 0 makes it
  0, and nothing has to be said about the log of 0.
-/

open MeasureTheory Set

namespace Surpyval.NP

/-- One row of the data: a unit that was watched after the age `entry` and seen to fail at `age`, or seen running at `age`. -/
structure Watched where
  /-- watched after this age; `⊥`: from the start -/
  entry : WithBot ℝ
  /-- the age of the failure, or the last age at which the unit was seen running -/
  age : ℝ
  /-- a failure, or still running -/
  failed : Bool
  /-- how many such units there are; any number above 0 -/
  n : ℝ

/-- The data make sense: a weight above 0, no unit last seen before it was watched, and no failure at the entry itself. -/
structure Watched.Legal (u : Watched) : Prop where
  n_pos : 0 < u.n
  entry_le : u.entry ≤ (u.age : WithBot ℝ)
  entry_lt : u.failed = true → u.entry < (u.age : WithBot ℝ)

/-- The ages after an entry. -/
def after (e : WithBot ℝ) : Set ℝ := {y | e < (y : WithBot ℝ)}

/-- The chance of a row under the distribution `P`, given that the unit lived past its entry. -/
noncomputable def Watched.chance (P : Measure ℝ) (u : Watched) : ℝ :=
  (if u.failed then P.real {u.age} else P.real (Ioi u.age)) / P.real (after u.entry)

variable {ι : Type*} [Fintype ι]

/-- The likelihood of the rows under `P`. -/
noncomputable def lik (D : ι → Watched) (P : Measure ℝ) : ℝ := ∏ i, (D i).chance P ^ (D i).n

/-- `P` can be asked: under it every unit had a chance to live past its entry. -/
def Allowed (D : ι → Watched) (P : Measure ℝ) : Prop := ∀ i, 0 < P.real (after (D i).entry)

/-- `P` is a best answer: no distribution whatever makes the rows more likely. -/
def Best (D : ι → Watched) (P : Measure ℝ) : Prop :=
  IsProbabilityMeasure P ∧ Allowed D P ∧
    ∀ Q : Measure ℝ, IsProbabilityMeasure Q → Allowed D Q → lik D Q ≤ lik D P

/-- The ages at which a unit failed: the page's `x_1 < ... < x_m`. -/
noncomputable def failTimes (D : ι → Watched) : Finset ℝ :=
  (Finset.univ.filter fun i => (D i).failed = true).image fun i => (D i).age

open Classical in
/-- How many failed at `t`: the page's `d_j`. -/
noncomputable def deaths (D : ι → Watched) (t : ℝ) : ℝ :=
  ∑ i, if (D i).failed = true ∧ (D i).age = t then (D i).n else 0

open Classical in
/-- How many were at risk at `t`, watched before it and seen at it or later: the page's `r_j`. -/
noncomputable def atRisk (D : ι → Watched) (t : ℝ) : ℝ :=
  ∑ i, if (D i).entry < (t : WithBot ℝ) ∧ t ≤ (D i).age then (D i).n else 0

/-- A curve that falls at each failure age `s` by the share `h s` of what is left. -/
noncomputable def curve (D : ι → Watched) (h : ℝ → ℝ) (t : ℝ) : ℝ :=
  ∏ s ∈ (failTimes D).filter (· ≤ t), (1 - h s)

/-- The Kaplan-Meier share at `t`. -/
noncomputable def kmShare (D : ι → Watched) (t : ℝ) : ℝ := deaths D t / atRisk D t

/-- The Kaplan-Meier estimate of the chance to live past `t`. -/
noncomputable def kaplanMeier (D : ι → Watched) (t : ℝ) : ℝ := curve D (kmShare D) t

/-- A curve at an entry: 1 for a unit that was watched from the start. -/
noncomputable def atEntry (S : ℝ → ℝ) (e : WithBot ℝ) : ℝ := e.recBotCoe 1 S

/-- The distribution `P` has the curve `S` up to the last age at which a unit was seen. (An estimate says nothing of later ages.) -/
def HasCurve (D : ι → Watched) (P : Measure ℝ) (S : ℝ → ℝ) : Prop :=
  ∀ t, (∃ i, t ≤ (D i).age) → P.real (Ioi t) = S t

/-- The share of the units that lived until `t` that fails at `t`, under `P`: the page's `h_j`. -/
noncomputable def share (P : Measure ℝ) (t : ℝ) : ℝ := P.real {t} / P.real (Ici t)

/-- The log of the likelihood is the sum that the page has, where no row has the chance 0. -/
theorem log_lik (D : ι → Watched) (P : Measure ℝ) (h : ∀ i, 0 < (D i).chance P) :
    Real.log (lik D P) = ∑ i, (D i).n * Real.log ((D i).chance P) := by
  rw [lik, Real.log_prod fun i _ => (Real.rpow_pos_of_pos (h i) _).ne']
  exact Finset.sum_congr rfl fun i _ => Real.log_rpow (h i) _

end Surpyval.NP
