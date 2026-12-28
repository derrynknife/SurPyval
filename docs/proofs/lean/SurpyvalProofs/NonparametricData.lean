import Mathlib

/-!
# What the theorems on the non-parametric models are about

The rows, the chance of a row and the likelihood, for **any** distribution: `P` is any probability measure on the ages. This file is the
part to compare with "Exact formulas" in `docs/proofs/nonparametric.rst`; the two short theorems in it say that the likelihoods are what the page has.

* A row (`Watched`) is a failure at a known age, or a unit still running, with a count or weight `n` and the age `entry` after which it was watched
  (`⊥` if from the start, `tl` in SurPyval).
* A failure at the age `x` has the chance `P {x}`, a running unit `P (x, ∞)`. Either is divided by the chance to live past the entry.
* The likelihood is the product of the chances, each to the power `n`. It is a product and not a sum of logs, so a row with the chance 0 makes it
  0, and nothing has to be said about the log of 0.

The second half is "Masses on sets": a row says that what was observed is in a set `B i`, a point or a range of ages, a rectangle, or pairs of an age and a cause. `X` is
any space in which such sets can be measured.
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

/-! ## Failures of several causes -/

section Causes

variable {κ : Type*} [Fintype κ] [MeasurableSpace κ]

/-- The likelihood with causes: `P` is a distribution of the pair of the age and the cause, and `c i` the cause of the failure `i` (of a unit still running it says nothing). -/
noncomputable def causeLik (D : ι → Watched) (c : ι → κ) (P : Measure (ℝ × κ)) : ℝ :=
  ∏ i, ((if (D i).failed then P.real {((D i).age, c i)} else P.real (Ioi (D i).age ×ˢ univ)) / P.real (after (D i).entry ×ˢ univ)) ^ (D i).n

/-- `P` is a best answer among all distributions of the pair under which every unit had a chance to live past its entry. -/
def CauseBest (D : ι → Watched) (c : ι → κ) (P : Measure (ℝ × κ)) : Prop :=
  IsProbabilityMeasure P ∧ (∀ i, 0 < P.real (after (D i).entry ×ˢ univ)) ∧
    ∀ Q : Measure (ℝ × κ), IsProbabilityMeasure Q → (∀ i, 0 < Q.real (after (D i).entry ×ˢ univ)) → causeLik D c Q ≤ causeLik D c P

open Classical in
/-- How many failed of the cause `k` at `t`: the page's `d_jk`. -/
noncomputable def deathsBy (D : ι → Watched) (c : ι → κ) (t : ℝ) (k : κ) : ℝ :=
  ∑ i, if (D i).failed = true ∧ (D i).age = t ∧ c i = k then (D i).n else 0

/-- The Aalen-Johansen estimate of the chance to have failed of the cause `k` by the age `t`: at each failure age the Kaplan-Meier estimate just before it, times `d_jk / r_j`. -/
noncomputable def aalenJohansen (D : ι → Watched) (c : ι → κ) (k : κ) (t : ℝ) : ℝ :=
  ∑ s ∈ (failTimes D).filter (· ≤ t), (∏ u ∈ (failTimes D).filter (· < s), (1 - kmShare D u)) * (deathsBy D c s k / atRisk D s)

/-- `P` has these cumulative incidences up to the last age at which a unit was seen. -/
def HasIncidences (D : ι → Watched) (P : Measure (ℝ × κ)) (F : κ → ℝ → ℝ) : Prop :=
  ∀ k t, (∃ i, t ≤ (D i).age) → P.real (Iic t ×ˢ {k}) = F k t

end Causes

/-! ## Cumulative hazards, for what the Nelson-Aalen estimate is the answer to -/

/-- A cumulative hazard that moves at the failure ages alone, by the step `a s` at the age `s`. -/
noncomputable def stepHazard (D : ι → Watched) (a : ℝ → ℝ) (t : ℝ) : ℝ := ∑ s ∈ (failTimes D).filter (· ≤ t), a s

/-- A cumulative hazard at an entry: 0 for a unit that was watched from the start. -/
noncomputable def hazardAtEntry (H : ℝ → ℝ) (e : WithBot ℝ) : ℝ := e.recBotCoe 0 H

/-- How many failures the cumulative hazard `H` expects up to the age `t`: the sum over the units of what `H` gains while the unit is watched, up to `t`. -/
noncomputable def expected (D : ι → Watched) (H : ℝ → ℝ) (t : ℝ) : ℝ :=
  ∑ i, (D i).n * (H (min (D i).age t) - hazardAtEntry H (min (D i).entry (t : WithBot ℝ)))

open Classical in
/-- How many failed up to the age `t`. -/
noncomputable def seenBy (D : ι → Watched) (t : ℝ) : ℝ := ∑ i, if (D i).failed = true ∧ (D i).age ≤ t then (D i).n else 0

/-- The Poisson form of the likelihood, for a cumulative hazard that is any finite measure `H` on the ages: a unit adds `exp (-H(entry, age])`, and a failure `H {age}` besides. -/
noncomputable def hazardLik (D : ι → Watched) (H : Measure ℝ) : ℝ :=
  ∏ i, ((if (D i).failed then H.real {(D i).age} else 1) * Real.exp (-H.real (after (D i).entry ∩ Iic (D i).age))) ^ (D i).n

/-- The Nelson-Aalen estimate as a measure: the mass `d / r` at each failure age. -/
noncomputable def nelsonAalenMeasure (D : ι → Watched) : Measure ℝ :=
  ∑ t ∈ failTimes D, ENNReal.ofReal (deaths D t / atRisk D t) • Measure.dirac t

/-! ## Masses on sets -/

variable {X : Type*} [MeasurableSpace X]

/-- The likelihood of rows that say "in the set `B i`", each with the count or weight `n i`. -/
noncomputable def setLik (B : ι → Set X) (n : ι → ℝ) (P : Measure X) : ℝ := ∏ i, P.real (B i) ^ n i

/-- `P` is a best answer: no distribution whatever makes the rows more likely. -/
def SetBest (B : ι → Set X) (n : ι → ℝ) (P : Measure X) : Prop :=
  IsProbabilityMeasure P ∧ ∀ Q : Measure X, IsProbabilityMeasure Q → setLik B n Q ≤ setLik B n P

/-- The rows whose set holds the point `x`: the page's `I(x)`. -/
def seen (B : ι → Set X) (x : X) : Set ι := {i | x ∈ B i}

/-- The page's chosen points: one for each `I(x)` that is not part of a larger one. -/
structure IsPoints (B : ι → Set X) (T : Finset X) : Prop where
  covers : ∀ x, ∃ y ∈ T, seen B x ⊆ seen B y
  largest : ∀ y ∈ T, ∀ x, seen B y ⊆ seen B x → seen B x = seen B y
  distinct : ∀ y ∈ T, ∀ z ∈ T, seen B y = seen B z → y = z

/-- The numbers `p` are masses: none below 0, with the sum 1. -/
def IsMasses {κ : Type*} [Fintype κ] (p : κ → ℝ) : Prop := (∀ y, 0 ≤ p y) ∧ ∑ y, p y = 1

/-- The distribution with the masses `p` on the points `T`. -/
noncomputable def masses (T : Finset X) (p : T → ℝ) : Measure X := ∑ y : T, ENNReal.ofReal (p y) • Measure.dirac (y : X)

open Classical in
/-- The page's `G_k`, at any point `x`: the counts of the rows that hold `x`, each over the row's chance. -/
noncomputable def gain (B : ι → Set X) (n : ι → ℝ) (P : Measure X) (x : X) : ℝ :=
  ∑ i, if x ∈ B i then n i / P.real (B i) else 0

/-- One step of the EM (self-consistency) algorithm on the masses `p`: `p_k G_k / N`. -/
noncomputable def emStep (B : ι → Set X) (n : ι → ℝ) (T : Finset X) (p : T → ℝ) : T → ℝ :=
  fun y => p y * gain B n (masses T p) y / ∑ i, n i

/-- The masses after `t` steps from `p`. -/
noncomputable def em (B : ι → Set X) (n : ι → ℝ) (T : Finset X) (p : T → ℝ) (t : ℕ) : T → ℝ := (emStep B n T)^[t] p

/-! ## Windows: units seen only because they failed in a range of ages -/

/-- Rows with windows: the row `i` was seen only because its failure lay in `W i`, and says that it lay in the part `S i` of it. The page has them on finitely many
pieces, runs of ages; here they are any sets that can be measured, in any space. -/
structure IsWindows (S W : ι → Set X) (n : ι → ℝ) : Prop where
  sub : ∀ i, S i ⊆ W i
  nonempty : ∀ i, (S i).Nonempty
  measS : ∀ i, MeasurableSet (S i)
  measW : ∀ i, MeasurableSet (W i)
  n_pos : ∀ i, 0 < n i

/-- The likelihood of the rows under `P`: each has the chance of its support, given its window. -/
noncomputable def windowLik (S W : ι → Set X) (n : ι → ℝ) (P : Measure X) : ℝ := ∏ i, (P.real (S i) / P.real (W i)) ^ n i

/-- `P` is a best answer among all distributions under which every row could have been seen. -/
def WindowBest (S W : ι → Set X) (n : ι → ℝ) (P : Measure X) : Prop :=
  IsProbabilityMeasure P ∧ (∀ i, 0 < P.real (W i)) ∧
    ∀ Q : Measure X, IsProbabilityMeasure Q → (∀ i, 0 < Q.real (W i)) → windowLik S W n Q ≤ windowLik S W n P

/-- The page's closed sets: every row whose window meets `A` has a support that meets `A`. -/
def ClosedSet (S W : ι → Set X) (A : Set X) : Prop := ∀ i, (W i ∩ A).Nonempty → (S i ∩ A).Nonempty

/-- Two failures, at the ages `x i` and `x j`, that one window holds. -/
def Linked (x : ι → X) (W : ι → Set X) (i j : ι) : Prop := ∃ k, x i ∈ W k ∧ x j ∈ W k

/-- The failures `i` and `j` are in one block: linked, directly or through others. -/
def Joined (x : ι → X) (W : ι → Set X) : ι → ι → Prop := Relation.ReflTransGen (Linked x W)

/-- The windows of the rows `i` and `j` share a point of some support. -/
def RowLinked (S W : ι → Set X) (i j : ι) : Prop := ∃ y, (∃ k, y ∈ S k) ∧ y ∈ W i ∧ y ∈ W j

/-- The rows `i` and `j` are in one block: linked, directly or through others. -/
def RowJoined (S W : ι → Set X) : ι → ι → Prop := Relation.ReflTransGen (RowLinked S W)

noncomputable instance (S W : ι → Set X) (i : ι) : DecidablePred (RowJoined S W i) := Classical.decPred _

/-- `P` is a best answer for the rows of the block of `i` alone. -/
abbrev BlockBest (S W : ι → Set X) (n : ι → ℝ) (i : ι) (P : Measure X) : Prop :=
  WindowBest (fun k : {k // RowJoined S W i k} => S k) (fun k : {k // RowJoined S W i k} => W k) (fun k : {k // RowJoined S W i k} => n k) P

/-- The page's stable run, among ages or any other points in an order: a run that does not hold all points of the supports, holds some support, and holds the window of every row whose support it holds. -/
structure StableRun [LinearOrder X] (S W : ι → Set X) (R : Set X) : Prop where
  run : R.OrdConnected
  not_all : ∃ i, ∃ y ∈ S i, y ∉ R
  holds : ∃ i, S i ⊆ R
  stable : ∀ i, S i ⊆ R → W i ⊆ R

/-- The page's gap, for windows without a last age: some unit enters after `k`, and every unit that had entered by `k` may have failed by `k`. -/
def Gap [LinearOrder X] (S W : ι → Set X) (k : X) : Prop := (∃ i, k ∉ W i) ∧ ∀ i, k ∈ W i → ∃ s ∈ S i, s ≤ k

/-- The log of this likelihood is the page's `∑ n_i log P(B_i)`, where no row has the chance 0. -/
theorem log_setLik (B : ι → Set X) (n : ι → ℝ) (P : Measure X) (h : ∀ i, 0 < P.real (B i)) :
    Real.log (setLik B n P) = ∑ i, n i * Real.log (P.real (B i)) := by
  rw [setLik, Real.log_prod fun i _ => (Real.rpow_pos_of_pos (h i) _).ne']
  exact Finset.sum_congr rfl fun i _ => Real.log_rpow (h i) _

end Surpyval.NP
