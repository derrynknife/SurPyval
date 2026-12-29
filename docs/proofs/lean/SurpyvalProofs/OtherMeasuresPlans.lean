import SurpyvalProofs.OtherMeasuresPivotLaw
import SurpyvalProofs.PlotPivot

/-!
# The pivot of a plot, for the three plans

`docs/proofs/other_measures.rst`, the second half of Theorem 27: complete samples, samples that end at a failure set beforehand (type II), and samples from which after each failure a number of units set beforehand, chosen
by a draw among those left, is taken away (progressive type II). All three are a `Plan`: `k` stages, at each of which the first of the units on test fails and `away j` others are then taken away.
-/

open Set Filter Topology MeasureTheory ProbabilityTheory
open Surpyval.OtherMeasuresPivotLaw

set_option linter.unusedSectionVars false

namespace Surpyval.OtherMeasuresPlans

/-! ## A plan -/

/-- A plan for `n` units with a draw in `V`. After the failure at the stage `j` the draw takes away units among those left, `A`. It does not look at the ages. -/
structure Plan (n : ℕ) (V : Type*) where
  /-- the number of failures seen -/
  stages : ℕ
  /-- how many are taken away after each, set beforehand -/
  away : ℕ → ℕ
  /-- which ones -/
  take : V → ℕ → Finset (Fin n) → Finset (Fin n)
  among : ∀ v j A, take v j A ⊆ A
  number : ∀ v j A, away j ≤ A.card → (take v j A).card = away j
  /-- there are units enough -/
  enough : stages + ∑ j ∈ Finset.range stages, away j ≤ n

variable {n : ℕ} [NeZero n] {V : Type*}

open Classical in
/-- The unit of `A` that fails first. -/
noncomputable def first (z : Fin n → ℝ) (A : Finset (Fin n)) : Fin n := if h : ∃ i ∈ A, ∀ i' ∈ A, z i ≤ z i' then h.choose else 0

lemma first_spec (z : Fin n → ℝ) {A : Finset (Fin n)} (h : A.Nonempty) : first z A ∈ A ∧ ∀ i ∈ A, z (first z A) ≤ z i := by
  have e := A.exists_min_image z h
  unfold first; rw [dite_eq_left e]; exact e.choose_spec

/-- Two sets of ages in the same order. -/
def SameOrder (z z' : Fin n → ℝ) : Prop := ∀ i i', z i ≤ z i' ↔ z' i ≤ z' i'

lemma first_same {z z' : Fin n → ℝ} (h : SameOrder z z') (A : Finset (Fin n)) : first z A = first z' A := by
  have : (fun i => i ∈ A ∧ ∀ i' ∈ A, z i ≤ z i') = fun i => i ∈ A ∧ ∀ i' ∈ A, z' i ≤ z' i' := funext fun i => by simp only [h i]
  unfold first; simp only [this]

lemma same_move (z : Fin n → ℝ) (u : ℝ) {b : ℝ} (hb : 0 < b) : SameOrder (fun i => u + b * z i) z := fun i i' => by
  constructor
  · intro h; exact le_of_mul_le_mul_left (by linarith) hb
  · intro h; linarith [mul_le_mul_of_nonneg_left h hb.le]

namespace Plan
variable (P : Plan n V)

open Classical in
/-- The units on test just before the failure at the stage `j`. -/
noncomputable def running (z : Fin n → ℝ) (v : V) : ℕ → Finset (Fin n)
  | 0 => Finset.univ
  | j + 1 => (running z v j).erase (first z (running z v j)) \ P.take v j ((running z v j).erase (first z (running z v j)))

/-- The unit that fails at the stage `j`, and its age. -/
noncomputable def fails (z : Fin n → ℝ) (v : V) (j : ℕ) : Fin n := first z (P.running z v j)
noncomputable def age (z : Fin n → ℝ) (v : V) (j : ℕ) : ℝ := z (P.fails z v j)

variable {P}

lemma running_same {z z' : Fin n → ℝ} (h : SameOrder z z') (v : V) (j : ℕ) : P.running z v j = P.running z' v j := by
  induction j with
  | zero => rfl
  | succ j ih => simp only [running, ih, first_same h]

/-- Which unit fails depends on the order of the ages alone. -/
lemma fails_same {z z' : Fin n → ℝ} (h : SameOrder z z') (v : V) (j : ℕ) : P.fails z v j = P.fails z' v j := by
  unfold fails; rw [running_same h, first_same h]

/-- The numbers on test are set beforehand. -/
theorem running_card (z : Fin n → ℝ) (v : V) {j : ℕ} (hj : j ≤ P.stages) : (P.running z v j).card = n - j - ∑ i ∈ Finset.range j, P.away i ∧ j + ∑ i ∈ Finset.range j, P.away i ≤ n := by
  classical
  induction j with
  | zero => simp [running]
  | succ j ih =>
    obtain ⟨c, le⟩ := ih (by omega)
    have tot := P.enough
    have part : ∑ i ∈ Finset.range (j + 1), P.away i ≤ ∑ i ∈ Finset.range P.stages, P.away i := Finset.sum_le_sum_of_subset (Finset.range_mono hj)
    rw [Finset.sum_range_succ] at part ⊢
    have ne : (P.running z v j).Nonempty := by rw [← Finset.card_pos, c]; omega
    have ce := Finset.card_erase_of_mem (first_spec z ne).1
    refine ⟨?_, by omega⟩
    simp only [running]
    rw [Finset.card_sdiff_of_subset (P.among _ _ _), P.number _ _ _ (by rw [ce, c]; omega), ce, c]
    omega

lemma running_nonempty (z : Fin n → ℝ) (v : V) {j : ℕ} (hj : j < P.stages) : (P.running z v j).Nonempty := by
  rw [← Finset.card_pos, (running_card z v hj.le).1]
  have := (running_card (P := P) z v (show j + 1 ≤ P.stages from hj)).2
  rw [Finset.sum_range_succ] at this
  omega

lemma running_anti (z : Fin n → ℝ) (v : V) : Antitone (P.running z v) := antitone_nat_of_succ_le fun j => by
  classical
  exact Finset.sdiff_subset.trans (Finset.erase_subset _ _)

/-- The ages of failure rise. -/
lemma age_lt {z : Fin n → ℝ} (inj : Function.Injective z) (v : V) {i j : ℕ} (hij : i < j) (hj : j < P.stages) : P.age z v i < P.age z v j := by
  classical
  have si := first_spec z (running_nonempty (P := P) z v (hij.trans hj))
  have sj := first_spec z (running_nonempty (P := P) z v hj)
  have m : P.fails z v j ∈ P.running z v (i + 1) := running_anti z v hij sj.1
  have m' := Finset.mem_erase.1 (Finset.sdiff_subset m)
  exact lt_of_le_of_ne (si.2 _ m'.2) fun e => m'.1 (inj e).symm

/-- Ages moved by `u` and stretched by `b` fail at ages moved and stretched. -/
lemma age_move (z : Fin n → ℝ) (v : V) (j : ℕ) (u : ℝ) {b : ℝ} (hb : 0 < b) : P.age (fun i => u + b * z i) v j = u + b * P.age z v j := by
  unfold age; rw [fails_same (same_move z u hb)]

end Plan

/-! ## Measurable -/

open Classical in
/-- What depends on the order of the ages alone is measurable. -/
lemma measurable_of_order {β : Type*} [MeasurableSpace β] {f : (Fin n → ℝ) → β} (h : ∀ z z', SameOrder z z' → f z = f z') : Measurable f := by
  let pat : (Fin n → ℝ) → Finset (Fin n × Fin n) := fun z => Finset.univ.filter fun q => z q.1 ≤ z q.2
  have mp : ∀ π, MeasurableSet (pat ⁻¹' {π}) := fun π => by
    have : pat ⁻¹' {π} = ⋂ q : Fin n × Fin n, {z | z q.1 ≤ z q.2 ↔ q ∈ π} := by
      ext z; simp only [pat, mem_preimage, mem_singleton_iff, mem_iInter, mem_ofPred_eq, Finset.ext_iff, Finset.mem_filter, Finset.mem_univ, true_and]
    rw [this]
    refine MeasurableSet.iInter fun q => ?_
    by_cases k : q ∈ π
    · simp only [k, iff_true]; exact measurableSet_le (measurable_pi_apply _) (measurable_pi_apply _)
    · simp only [k, iff_false, not_le]; exact measurableSet_lt (measurable_pi_apply _) (measurable_pi_apply _)
  intro S _
  have : f ⁻¹' S = ⋃ π ∈ {π | ∃ z, pat z = π ∧ f z ∈ S}, pat ⁻¹' {π} := by
    ext z
    simp only [mem_preimage, mem_iUnion, mem_ofPred_eq, mem_singleton_iff, exists_prop]
    constructor
    · intro k; exact ⟨_, ⟨z, rfl, k⟩, rfl⟩
    · rintro ⟨π, ⟨z', e, k⟩, e'⟩
      have : SameOrder z z' := fun i i' => by
        have := Finset.ext_iff.1 (e'.trans e.symm) (i, i'); simpa [pat] using this
      rwa [h z z' this]
  rw [this]
  exact MeasurableSet.biUnion (Set.to_countable _) fun π _ => mp π

lemma Plan.age_meas (P : Plan n V) (v : V) (j : ℕ) : Measurable fun z => P.age z v j := by
  classical
  have : (fun z => P.age z v j) = fun z => ∑ i, if P.fails z v j = i then z i else 0 := funext fun z => by simp [Plan.age]
  rw [this]
  refine Finset.measurable_sum _ fun i _ => Measurable.ite ?_ (measurable_pi_apply i) measurable_const
  exact (measurable_of_order (β := Fin n) (f := fun z => P.fails z v j) fun z z' h => Plan.fails_same h v j) (measurableSet_singleton i)

/-- No two units fail at one age. -/
def Apart (n : ℕ) : Set (Fin n → ℝ) := {z | Function.Injective z}

omit [NeZero n] in
lemma apart_meas : MeasurableSet (Apart n) := by
  have : Apart n = ⋂ (i : Fin n) (j : Fin n) (_ : i ≠ j), {z | z i ≠ z j} := by
    ext z; simp only [Apart, Function.Injective, mem_ofPred_eq, mem_iInter]
    exact ⟨fun h i j k e => k (h e), fun h i j e => by by_contra k; exact h i j k e⟩
  rw [this]
  exact .iInter fun i => .iInter fun j => .iInter fun _ => (measurableSet_eq_fun (measurable_pi_apply i) (measurable_pi_apply j)).compl

omit [NeZero n] in
/-- Independent ages with a density are different, with probability 1. -/
lemma apart_full {base : Measure ℝ} [IsProbabilityMeasure base] (ac : base ≪ volume) : (Measure.pi fun _ : Fin n => base) (Apart n)ᶜ = 0 := by
  have na : ∀ c : ℝ, base {c} = 0 := fun c => ac (by simp)
  have ind : iIndepFun (fun (i : Fin n) (z : Fin n → ℝ) => z i) (Measure.pi fun _ : Fin n => base) := iIndepFun_pi (X := fun _ => id) fun _ => aemeasurable_id
  have := OtherMeasuresExact.values_differ ind (fun i => (measurable_pi_apply i).aemeasurable) fun i c => by
    have := (measurePreserving_eval (fun _ : Fin n => base) i).measure_preimage (measurableSet_singleton c).nullMeasurableSet
    rw [na] at this; exact this
  exact ae_iff.1 this

/-! ## The points and the line -/

variable {κ : Type*} [Fintype κ] {P : Plan n V}

/-- The age of the plotted point `i`: it is a failure of the stage `at_ i`, or a unit taken off then. -/
noncomputable def pointAge (P : Plan n V) (at_ : κ → Fin P.stages) (z : Fin n → ℝ) (v : V) (i : κ) : ℝ := P.age z v (at_ i)

/-- The positions `q` of the points, on the scale of the family, are set beforehand: they depend on the stages of the points alone. They do not fall with the age, and some two points differ in both. -/
def Sits (P : Plan n V) (at_ : κ → Fin P.stages) (q : κ → ℝ) : Prop := (∀ i j, at_ i < at_ j → q i ≤ q j) ∧ ∃ i j, at_ i < at_ j ∧ q i < q j

variable {at_ : κ → Fin P.stages} {q : κ → ℝ}

lemma rises (h : Sits P at_ q) {z : Fin n → ℝ} (hz : z ∈ Apart n) (v : V) : Rises Finset.univ (pointAge P at_ z v) q := by
  have lt : ∀ i j, at_ i < at_ j → pointAge P at_ z v i < pointAge P at_ z v j := fun i j k => Plan.age_lt hz v k (at_ j).2
  obtain ⟨h1, i, j, h2, h3⟩ := h
  refine ⟨fun i _ j _ k => h1 i j ?_, i, Finset.mem_univ _, j, Finset.mem_univ _, lt i j h2, h3⟩
  by_contra e
  rcases (not_lt.1 e).eq_or_lt with a | a
  · unfold pointAge at k; rw [a] at k; exact lt_irrefl _ k
  · exact absurd k (lt _ _ a).not_gt

lemma pointAge_move (z : Fin n → ℝ) (v : V) (u : ℝ) {b : ℝ} (hb : 0 < b) : pointAge P at_ (fun i => u + b * z i) v = fun i => u + b * pointAge P at_ z v i :=
  funext fun _ => Plan.age_move z v _ u hb

omit [NeZero n] in
lemma apart_move {z : Fin n → ℝ} (hz : z ∈ Apart n) (u : ℝ) {b : ℝ} (hb : 0 < b) : (fun i => u + b * z i) ∈ Apart n := fun i j e => hz (mul_left_cancel₀ hb.ne' (add_left_cancel e))

lemma avg_meas {f : κ → (Fin n → ℝ) → ℝ} (h : ∀ i, Measurable (f i)) : Measurable fun z => avg Finset.univ fun i => f i z := by
  unfold avg; exact (Finset.measurable_sum _ fun i _ => h i).div_const _
lemma cov_meas {f g : κ → (Fin n → ℝ) → ℝ} (h : ∀ i, Measurable (f i)) (h' : ∀ i, Measurable (g i)) : Measurable fun z => cov Finset.univ (fun i => f i z) fun i => g i z := by
  unfold cov; exact Finset.measurable_sum _ fun i _ => ((h i).sub (avg_meas h)).mul ((h' i).sub (avg_meas h'))

/-- The line by x on y (`rr="x"`) for a plan moves with the ages. -/
theorem line_moves_XY (h : Sits P at_ q) : Moves (Apart n) (fun z v => placeXY Finset.univ (pointAge P at_ z v) q) fun z v => spreadXY Finset.univ (pointAge P at_ z v) q := by
  have m : ∀ v i, Measurable fun z => pointAge P at_ z v i := fun v i => P.age_meas v _
  have s : ∀ v, Measurable fun z => spreadXY Finset.univ (pointAge P at_ z v) q := fun v => by
    unfold spreadXY lineSlopeLS; exact (cov_meas (fun _ => measurable_const) (m v)).div (cov_meas (fun _ => measurable_const) fun _ => measurable_const)
  refine ⟨fun z hz u b hb => apart_move hz u hb, fun z hz v u b hb => ?_, fun z hz v u b hb => ?_, fun z hz v => (spread_pos_both (rises h hz v)).1, fun v => ?_, fun v => (s v).indicator apart_meas⟩
  · rw [pointAge_move _ _ _ hb]; exact (pivot_XY (rises h hz v).nonempty u b _ q).2
  · rw [pointAge_move _ _ _ hb]; exact (pivot_XY (rises h hz v).nonempty u b _ q).1
  · refine Measurable.indicator ?_ apart_meas
    unfold placeXY lineStartLS; exact (avg_meas (m v)).sub ((s v).mul_const _)

/-- The line by y on x (`rr="y"`) too. -/
theorem line_moves_YX (h : Sits P at_ q) : Moves (Apart n) (fun z v => placeYX Finset.univ (pointAge P at_ z v) q) fun z v => spreadYX Finset.univ (pointAge P at_ z v) q := by
  have m : ∀ v i, Measurable fun z => pointAge P at_ z v i := fun v i => P.age_meas v _
  have s : ∀ v, Measurable fun z => lineSlopeLS Finset.univ (pointAge P at_ z v) q := fun v => by
    unfold lineSlopeLS; exact (cov_meas (m v) fun _ => measurable_const).div (cov_meas (m v) (m v))
  refine ⟨fun z hz u b hb => apart_move hz u hb, fun z hz v u b hb => ?_, fun z hz v u b hb => ?_, fun z hz v => (spread_pos_both (rises h hz v)).2, fun v => ?_, fun v => ?_⟩
  · rw [pointAge_move _ _ _ hb]; exact (pivot_YX (rises h hz v) u hb).2
  · rw [pointAge_move _ _ _ hb]; exact (pivot_YX (rises h hz v) u hb).1
  · refine Measurable.indicator ?_ apart_meas
    unfold placeYX lineStartLS; exact ((measurable_const.sub ((s v).mul (avg_meas (m v)))).neg).div (s v)
  · refine Measurable.indicator ?_ apart_meas
    unfold spreadYX; exact measurable_const.div (s v)

/-! ## Theorem 27 -/

variable [MeasurableSpace V] [Countable V] [MeasurableSingletonClass V] {Ω : Type*} [MeasurableSpace Ω] {Pr : Measure Ω} [IsProbabilityMeasure Pr] {base : Measure ℝ} [IsProbabilityMeasure base] {draw : Measure V}

open Classical in
/-- What Theorems 27 and 32 say of a fit with the place `U` and the spread `B`. The ages of the data are those of a member with the place `u` and the spread `b`, and `m` samples are simulated from the member `(0, 1)`, all by the same plan.
Each of the ratios `bHat / b` and `(uHat - (u + b c)) / bHat` (with `c = 0` for the place itself) of the data is below the `j`-th smallest simulated one with a chance of exactly `j / (m + 1)`. -/
def Exact (base : Measure ℝ) (draw : Measure V) (Pr : Measure Ω) (U B : (Fin n → ℝ) → V → ℝ) : Prop :=
  ∀ (m j : ℕ), j ≤ m + 1 → ∀ (u b : ℝ), 0 < b → ∀ (Y : Fin (m + 1) → Ω → Fin n → ℝ) (W : Fin (m + 1) → Ω → V), Draws base draw Pr (Y 0) (W 0) u b → (∀ i : Fin m, Draws base draw Pr (Y i.succ) (W i.succ) 0 1) →
    iIndepFun (fun i ω => (Y i ω, W i ω)) Pr →
      Pr.real {ω | (Finset.univ.filter fun i : Fin m => B (Y i.succ ω) (W i.succ ω) ≤ B (Y 0 ω) (W 0 ω) / b).card < j} = j / (m + 1) ∧
        ∀ c, Pr.real {ω | (Finset.univ.filter fun i : Fin m => (U (Y i.succ ω) (W i.succ ω) - c) / B (Y i.succ ω) (W i.succ ω) ≤ (U (Y 0 ω) (W 0 ω) - (u + b * c)) / B (Y 0 ω) (W 0 ω)).card < j} = j / (m + 1)

/-- A fit that moves with the ages, for units with a density. -/
theorem exact_of_moves {U B : (Fin n → ℝ) → V → ℝ} (ac : base ≪ volume) (h : Moves (Apart n) U B) : Exact base draw Pr U B := fun _ _ hj _ _ hb _ _ h0 hs ind =>
  ⟨spread_exact ac apart_meas (apart_full ac) h hj hb h0 hs ind, fun c => place_exact ac apart_meas (apart_full ac) h hj hb c h0 hs ind⟩

/-- **Theorem 27** of other_measures.rst, the interval, for the line by x on y. -/
theorem plot_exact_XY (ac : base ≪ volume) (h : Sits P at_ q) : Exact base draw Pr (fun z v => placeXY Finset.univ (pointAge P at_ z v) q) fun z v => spreadXY Finset.univ (pointAge P at_ z v) q :=
  exact_of_moves ac (line_moves_XY h)

/-- **Theorem 27** of other_measures.rst, the interval, for the line by y on x. -/
theorem plot_exact_YX (ac : base ≪ volume) (h : Sits P at_ q) : Exact base draw Pr (fun z v => placeYX Finset.univ (pointAge P at_ z v) q) fun z v => spreadYX Finset.univ (pointAge P at_ z v) q :=
  exact_of_moves ac (line_moves_YX h)

/-! ## The three plans -/

/-- Type II: the test ends at the failure `r`. -/
def typeII (n r : ℕ) (h : r ≤ n) : Plan n Unit where
  stages := r
  away _ := 0
  take _ _ _ := ∅
  among _ _ _ := Finset.empty_subset _
  number _ _ _ _ := rfl
  enough := by simpa using h

/-- Complete samples: all units fail. -/
def complete (n : ℕ) : Plan n Unit := typeII n n le_rfl

/-- Progressive type II. The draw gives an order of the units, and the first `away j` among those left are taken away. With every order as likely as any other that is a choice at random. -/
noncomputable def progressive (n r : ℕ) (away : ℕ → ℕ) (h : r + ∑ j ∈ Finset.range r, away j ≤ n) : Plan n (Equiv.Perm (Fin n)) where
  stages := r
  away := away
  take v j A := by
    classical
    exact if k : away j ≤ (A.map v.toEmbedding).card then (((A.map v.toEmbedding).orderEmbOfFin rfl |>.toEmbedding |> fun f => (Finset.univ.filter fun l : Fin (A.map v.toEmbedding).card => (l : ℕ) < away j).map f).map v.symm.toEmbedding) else ∅
  among v j A := by
    classical
    split_ifs
    · intro i hi
      simp only [Finset.mem_map] at hi
      obtain ⟨_, ⟨l, -, rfl⟩, rfl⟩ := hi
      have := Finset.orderEmbOfFin_mem (A.map v.toEmbedding) rfl l
      obtain ⟨a, ha, e⟩ := Finset.mem_map.1 this
      have e' : (A.map v.toEmbedding).orderEmbOfFin rfl l = v a := e.symm
      simpa [e'] using ha
    · exact Finset.empty_subset _
  number v j A h := by
    classical
    have k : away j ≤ (A.map v.toEmbedding).card := by rwa [Finset.card_map]
    rw [dite_eq_left k, Finset.card_map, Finset.card_map, Fin.card_filter_val_lt, min_eq_right k]
  enough := h

/-- In a complete sample or one of type II the stage `j` has the age of the `j`-th smallest of all: just `j` units are below it. -/
theorem typeII_order {r : ℕ} (h : r ≤ n) {z : Fin n → ℝ} (hz : z ∈ Apart n) {j : ℕ} (hj : j < r) :
    (Finset.univ.filter fun i => z i < (typeII n r h).age z () j).card = j := by
  classical
  have key : ∀ j ≤ r, (typeII n r h).running z () j = Finset.univ.filter fun i => ∀ l < j, (typeII n r h).age z () l < z i := fun j => by
    induction j with
    | zero => intro _; simp [Plan.running]
    | succ j ih =>
      intro hj
      have ih := ih (by omega)
      have s := first_spec z (Plan.running_nonempty (P := typeII n r h) z () (show j < r by omega))
      have un : (typeII n r h).running z () (j + 1) = ((typeII n r h).running z () j).erase (first z ((typeII n r h).running z () j)) := Finset.sdiff_empty
      ext i
      rw [un, Finset.mem_erase, Finset.mem_filter]
      simp only [Finset.mem_univ, true_and]
      constructor
      · rintro ⟨h1, h2⟩ l hl
        rcases Nat.lt_succ_iff_lt_or_eq.1 hl with k | rfl
        · have := ih ▸ h2; exact (Finset.mem_filter.1 this).2 l k
        · exact lt_of_le_of_ne (s.2 i h2) fun e => h1 (hz e).symm
      · intro k
        refine ⟨fun e => ?_, ?_⟩
        · have := k j (Nat.lt_succ_self j); rw [e] at this; exact lt_irrefl _ this
        · have : i ∈ (typeII n r h).running z () j := by rw [ih]; exact Finset.mem_filter.2 ⟨Finset.mem_univ _, fun l hl => k l (by omega)⟩
          exact this
  have c := (Plan.running_card (P := typeII n r h) z () (show j ≤ r from hj.le)).1
  have s := first_spec z (Plan.running_nonempty (P := typeII n r h) z () (show j < r from hj))
  have e : (Finset.univ.filter fun i => z i < (typeII n r h).age z () j) = ((typeII n r h).running z () j)ᶜ := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_compl]
    constructor
    · intro k m; exact absurd (s.2 i m) k.not_ge
    · intro k
      rw [key j hj.le] at k
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_forall, not_lt] at k
      obtain ⟨l, hl, le⟩ := k
      exact le.trans_lt (Plan.age_lt (P := typeII n r h) hz () hl hj)
  rw [e, Finset.card_compl, c, Fintype.card_fin]
  simp only [typeII, Finset.sum_const_zero]; omega

/-! ## Through the origin -/

/-- Ages above 0, no two the same. -/
def ApartAbove (n : ℕ) : Set (Fin n → ℝ) := Apart n ∩ {z | ∀ i, 0 < z i}

omit [NeZero n] in
lemma above_meas : MeasurableSet (ApartAbove n) := apart_meas.inter (by
  have : {z : Fin n → ℝ | ∀ i, 0 < z i} = ⋂ i, {z | 0 < z i} := by ext; simp
  rw [this]; exact .iInter fun i => measurableSet_lt measurable_const (measurable_pi_apply i))

omit [NeZero n] in
lemma above_full (ac : base ≪ volume) (pos : base (Iic 0) = 0) : (Measure.pi fun _ : Fin n => base) (ApartAbove n)ᶜ = 0 := by
  rw [ApartAbove, compl_inter]
  refine measure_union_null (apart_full ac) ?_
  have : {z : Fin n → ℝ | ∀ i, 0 < z i}ᶜ = ⋃ i, (Function.eval i) ⁻¹' Iic 0 := by ext z; simp
  rw [this]
  exact measure_iUnion_null fun i => by rw [(measurePreserving_eval (fun _ : Fin n => base) i).measure_preimage measurableSet_Iic.nullMeasurableSet, pos]

/-- The spread of the line through the origin, by y on x and by x on y. -/
noncomputable def rayYX (X q : κ → ℝ) : ℝ := (∑ i, X i ^ 2) / ∑ i, q i * X i
noncomputable def rayXY (X q : κ → ℝ) : ℝ := (∑ i, q i * X i) / ∑ i, q i ^ 2

/-- The positions of the Exponential and the Rayleigh are 0 or above, and not all 0. -/
theorem ray_stretches (h0 : ∀ i, 0 ≤ q i) (h1 : ∃ i, 0 < q i) :
    Stretches (ApartAbove n) (fun z v => rayYX (pointAge P at_ z v) q) ∧ Stretches (ApartAbove n) fun z v => rayXY (pointAge P at_ z v) q := by
  have m : ∀ v i, Measurable fun z => pointAge P at_ z v i := fun v i => P.age_meas v _
  have mv : ∀ z : Fin n → ℝ, ∀ v, ∀ b > 0, pointAge P at_ (fun i => b * z i) v = fun i => b * pointAge P at_ z v i := fun z v b hb => by
    simpa using pointAge_move (P := P) (at_ := at_) z v 0 hb
  have wi : ∀ z ∈ ApartAbove n, ∀ b > 0, (fun i => b * z i) ∈ ApartAbove n := fun z hz b hb => ⟨by simpa using apart_move hz.1 0 hb, fun i => mul_pos hb (hz.2 i)⟩
  obtain ⟨i0, hi0⟩ := h1
  have x0 : ∀ z ∈ ApartAbove n, ∀ v i, 0 < pointAge P at_ z v i := fun z hz v i => hz.2 _
  have a : ∀ z ∈ ApartAbove n, ∀ v, 0 < ∑ i, q i * pointAge P at_ z v i := fun z hz v =>
    Finset.sum_pos' (fun i _ => mul_nonneg (h0 i) (x0 z hz v i).le) ⟨i0, Finset.mem_univ _, mul_pos hi0 (x0 z hz v i0)⟩
  have b : ∀ z ∈ ApartAbove n, ∀ v, 0 < ∑ i, pointAge P at_ z v i ^ 2 := fun z hz v =>
    Finset.sum_pos' (fun i _ => sq_nonneg _) ⟨i0, Finset.mem_univ _, pow_pos (x0 z hz v i0) 2⟩
  have c : 0 < ∑ i, q i ^ 2 := Finset.sum_pos' (fun i _ => sq_nonneg _) ⟨i0, Finset.mem_univ _, pow_pos hi0 2⟩
  refine ⟨⟨wi, fun z hz v b hb => ?_, fun z hz v => div_pos (b z hz v) (a z hz v), fun v => ?_⟩, ⟨wi, fun z hz v b hb => ?_, fun z hz v => div_pos (a z hz v) c, fun v => ?_⟩⟩
  · rw [mv z v b hb]; exact (pivot_ray hb _ q).1
  · refine Measurable.indicator ?_ above_meas
    unfold rayYX; exact (Finset.measurable_sum _ fun i _ => (m v i).pow_const 2).div (Finset.measurable_sum _ fun i _ => (m v i).const_mul _)
  · rw [mv z v b hb]; exact (pivot_ray hb _ q).2
  · refine Measurable.indicator ?_ above_meas
    unfold rayXY; exact (Finset.measurable_sum _ fun i _ => (m v i).const_mul _).div measurable_const

open Classical in
/-- **Theorem 27** of other_measures.rst for the Exponential and the Rayleigh, whose line goes through the origin: a spread that is stretched with the ages gives exact intervals for `b`. -/
theorem exact_of_stretches {B : (Fin n → ℝ) → V → ℝ} (ac : base ≪ volume) (pos : base (Iic 0) = 0) (h : Stretches (ApartAbove n) B) {m j : ℕ} (hj : j ≤ m + 1) {b : ℝ} (hb : 0 < b)
    {Y : Fin (m + 1) → Ω → Fin n → ℝ} {W : Fin (m + 1) → Ω → V} (h0 : Draws base draw Pr (Y 0) (W 0) 0 b) (hs : ∀ i : Fin m, Draws base draw Pr (Y i.succ) (W i.succ) 0 1) (ind : iIndepFun (fun i ω => (Y i ω, W i ω)) Pr) :
    Pr.real {ω | (Finset.univ.filter fun i : Fin m => B (Y i.succ ω) (W i.succ ω) ≤ B (Y 0 ω) (W 0 ω) / b).card < j} = j / (m + 1) :=
  stretch_exact ac above_meas (above_full ac pos) h hj hb h0 hs ind

end Surpyval.OtherMeasuresPlans

#print axioms Surpyval.OtherMeasuresPlans.plot_exact_XY
#print axioms Surpyval.OtherMeasuresPlans.plot_exact_YX
#print axioms Surpyval.OtherMeasuresPlans.typeII_order
#print axioms Surpyval.OtherMeasuresPlans.ray_stretches
#print axioms Surpyval.OtherMeasuresPlans.exact_of_stretches
