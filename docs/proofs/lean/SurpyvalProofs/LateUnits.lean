import SurpyvalProofs.LateMeasureExists

/-!
# Units under watch on a line

Failures at known times and units still running, on a scale `t` that is the whole line: the age for a Gumbel, its log for a Weibull. Each was watched from a time `a` of its own, or from the start, which is minus infinity (`none`). A failure at the very time at which its watch began is allowed here:
for a GumbelLEV that is one at the end of its window. `watch` is the time under watch, each moment with the number of units under watch.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.LateUnits

open LateMeasure

/-- A unit: its last time, whether it failed then or was still running, from when on it was watched, and how many there are. -/
structure Watchee where
  t : ℝ
  failed : Bool
  a : Option ℝ
  n : ℝ

/-- A weight above 0, and an entry that is not after the last time. -/
def Watchee.Legal (u : Watchee) : Prop := 0 < u.n ∧ ∀ a, u.a = some a → a ≤ u.t

/-- It was watched for some time. -/
def Watchee.Seen (u : Watchee) : Prop := ∀ a, u.a = some a → a < u.t

/-- When it was under watch. -/
def Watchee.stretch (u : Watchee) : Set ℝ := match u.a with
  | none => Set.Iio u.t
  | some a => Set.Ioo a u.t

/-- `∫ exp (b t)` over that. -/
noncomputable def Watchee.grown (u : Watchee) (b : ℝ) : ℝ := match u.a with
  | none => exp (b * u.t) / b
  | some a => (exp (b * u.t) - exp (b * a)) / b

noncomputable def watch (units : List Watchee) : Measure ℝ := (units.map fun u => ENNReal.ofReal u.n • volume.restrict u.stretch).sum

/-- The number of failures. -/
noncomputable def failures (units : List Watchee) : ℝ := (units.map fun u => if u.failed then u.n else 0).sum

/-- Their mean time. -/
noncomputable def meanFailed (units : List Watchee) : ℝ := (units.map fun u => if u.failed then u.n * u.t else 0).sum / failures units

/-- The number of units watched from the start. -/
noncomputable def always (units : List Watchee) : ENNReal := (units.map fun u => if u.a = none then ENNReal.ofReal u.n else 0).sum

/-- All times at which the watch of a unit ended or began are between `al` and `M`; a unit that was not watched for any time does not count. -/
def Between (units : List Watchee) (al M : ℝ) : Prop := ∀ u ∈ units, u.Seen → u.t ≤ M ∧ al ≤ u.t ∧ ∀ a, u.a = some a → al ≤ a

lemma stretch_measurable (u : Watchee) : MeasurableSet u.stretch := by
  unfold Watchee.stretch; split
  exacts [measurableSet_Iio, measurableSet_Ioo]

lemma stretch_empty {u : Watchee} (h : ¬u.Seen) : u.stretch = ∅ := by
  unfold Watchee.stretch; split
  · next e => exact absurd (fun a ha => by rw [e] at ha; exact absurd ha (by simp)) h
  · next a e => exact Set.Ioo_eq_empty fun hlt => h fun a' ha => by rw [e] at ha; rwa [← Option.some.inj ha]

lemma watch_cons (u : Watchee) (units : List Watchee) : watch (u :: units) = ENNReal.ofReal u.n • volume.restrict u.stretch + watch units := by
  unfold watch; rw [List.map_cons, List.sum_cons]

lemma one_le_watch {units : List Watchee} {u : Watchee} (h : u ∈ units) : ENNReal.ofReal u.n • volume.restrict u.stretch ≤ watch units := by
  induction units with
  | nil => exact absurd h List.not_mem_nil
  | cons v units ih =>
    rw [watch_cons]
    rcases List.mem_cons.mp h with rfl | h
    · exact Measure.le_add_right le_rfl
    · exact (ih h).trans (Measure.le_add_left le_rfl)

lemma grown_is (u : Watchee) (hu : u.Legal) {b : ℝ} (hb : 0 < b) : IntegrableOn (fun t => exp (b * t)) u.stretch ∧ ∫ t in u.stretch, exp (b * t) = u.grown b := by
  have hle := hu.2
  unfold Watchee.stretch Watchee.grown
  split
  · exact ⟨(integrableOn_exp_mul_Iic hb _).mono_set Set.Iio_subset_Iic_self, by rw [← integral_Iic_eq_integral_Iio, integral_exp_mul_Iic hb]⟩
  · next a e =>
    have hle := hle a e
    refine ⟨(integrableOn_exp_mul_Iic hb u.t).mono_set fun x hx => hx.2.le, ?_⟩
    rw [← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le hle,
      ← intervalIntegral.integral_Iic_sub_Iic (integrableOn_exp_mul_Iic hb _) (integrableOn_exp_mul_Iic hb _), integral_exp_mul_Iic hb, integral_exp_mul_Iic hb]
    ring

/-- `whole` for units: the sum. -/
lemma whole_units {units : List Watchee} (h : ∀ u ∈ units, u.Legal) {b : ℝ} (hb : 0 < b) :
    Integrable (fun t : ℝ => exp (b * t)) (watch units) ∧ whole (watch units) b = (units.map fun u => u.n * u.grown b).sum := by
  have key : Integrable (fun t : ℝ => exp (b * t)) (watch units) ∧ ∫ t, exp (b * t) ∂watch units = (units.map fun u => u.n * u.grown b).sum := by
    induction units with
    | nil => simp [watch]
    | cons u units ih =>
      obtain ⟨i1, i2⟩ := ih fun v hv => h v (List.mem_cons_of_mem _ hv)
      have hu := h u List.mem_cons_self
      obtain ⟨j1, j2⟩ := grown_is u hu hb
      have j1' : Integrable (fun t : ℝ => exp (b * t)) (ENNReal.ofReal u.n • volume.restrict u.stretch) := Integrable.smul_measure j1 ENNReal.ofReal_ne_top
      rw [watch_cons]
      refine ⟨j1'.add_measure i1, ?_⟩
      rw [integral_add_measure j1' i1, i2, integral_smul_measure, j2, ENNReal.toReal_ofReal hu.1.le, List.map_cons, List.sum_cons, smul_eq_mul]
  refine ⟨key.1, ?_⟩
  rw [← key.2]; unfold whole tiltInt; simp only [pow_zero, one_mul]

section Ends

variable {units : List Watchee} {al M : ℝ} (hw : Between units al M)

include hw

lemma stretch_ends {u : Watchee} (hu : u ∈ units) {x : ℝ} (hx : x ∈ u.stretch) : x ≤ M := by
  by_cases h : u.Seen
  · have := (hw u hu h).1
    unfold Watchee.stretch at hx
    split at hx
    · exact (le_of_lt hx).trans this
    · exact hx.2.le.trans this
  · rw [stretch_empty h] at hx; exact absurd hx (Set.notMem_empty x)

lemma units_above : watch units (Set.Ioi M) = 0 := by
  have key : ∀ l : List Watchee, (∀ u ∈ l, u ∈ units) → watch l (Set.Ioi M) = 0 := by
    intro l
    induction l with
    | nil => intro _; simp [watch]
    | cons u l ih =>
      intro hl
      rw [watch_cons, add_apply, ih fun r hr => hl r (List.mem_cons_of_mem _ hr), add_zero, smul_apply, Measure.restrict_apply measurableSet_Ioi]
      have : Set.Ioi M ∩ u.stretch = ∅ := Set.eq_empty_of_forall_notMem fun x hx => not_le.mpr hx.1 (stretch_ends hw (hl u List.mem_cons_self) hx.2)
      rw [this]; simp
  exact key units fun _ h => h

lemma units_below : (watch units).restrict (Set.Iio al) = always units • volume.restrict (Set.Iio al) := by
  have key : ∀ l : List Watchee, (∀ u ∈ l, u ∈ units) → (watch l).restrict (Set.Iio al) = always l • volume.restrict (Set.Iio al) := by
    intro l
    induction l with
    | nil => intro _; simp [watch, always]
    | cons u l ih =>
      intro hl
      have ef : always (u :: l) = (if u.a = none then ENNReal.ofReal u.n else 0) + always l := by unfold always; rw [List.map_cons, List.sum_cons]
      rw [watch_cons, Measure.restrict_add, ih fun r hr => hl r (List.mem_cons_of_mem _ hr), ef, add_smul]
      congr 1
      rw [Measure.restrict_smul, Measure.restrict_restrict measurableSet_Iio]
      have hu := hl u List.mem_cons_self
      unfold Watchee.stretch
      split
      · next e =>
        have := (hw u hu (fun a ha => by rw [e] at ha; exact absurd ha (by simp))).2.1
        rw [ite_eq_left e, Set.inter_eq_left.mpr (Set.Iio_subset_Iio this)]
      · next a e =>
        rw [ite_eq_right (by rw [e]; simp)]
        have : Set.Iio al ∩ Set.Ioo a u.t = ∅ := by
          refine Set.eq_empty_of_forall_notMem fun x hx => ?_
          have hx1 : x < al := hx.1
          have := (hw u hu (fun a' ha => by rw [e] at ha; rw [← Option.some.inj ha]; exact hx.2.1.trans hx.2.2)).2.2 a e
          linarith [hx.2.1]
        rw [this]; simp
  exact key units fun _ h => h

omit hw in
lemma units_finite (a c : ℝ) : watch units (Set.Icc a c) ≠ ⊤ := by
  induction units with
  | nil => simp [watch]
  | cons u l ih =>
    rw [watch_cons, add_apply, smul_apply, smul_eq_mul]
    refine ENNReal.add_ne_top.mpr ⟨ENNReal.mul_ne_top ENNReal.ofReal_ne_top ?_, ih⟩
    exact ((Measure.restrict_apply_le _ _).trans_lt (by rw [Real.volume_Icc]; exact ENNReal.ofReal_lt_top)).ne

omit hw in
lemma always_ne_top : always units ≠ ⊤ := by
  induction units with
  | nil => simp [always]
  | cons u l ih =>
    unfold always; rw [List.map_cons, List.sum_cons]
    refine ENNReal.add_ne_top.mpr ⟨?_, ih⟩
    split_ifs
    exacts [ENNReal.ofReal_ne_top, ENNReal.zero_ne_top]

/-- Some unit was watched from the start. -/
theorem units_tail (h : ∀ u ∈ units, u.Legal) (haM : al ≤ M) (hs : ∃ u ∈ units, u.a = none) : Tail (watch units) (always units) al M where
  pos := by
    obtain ⟨u, hu, e⟩ := hs
    have k : ENNReal.ofReal u.n ≤ always units := by
      have : (if u.a = none then ENNReal.ofReal u.n else 0) ≤ always units := List.single_le_sum (by simp) _ (List.mem_map_of_mem hu)
      rwa [ite_eq_left e] at this
    intro h0
    rw [h0, nonpos_iff_eq_zero, ENNReal.ofReal_eq_zero] at k
    linarith [(h u hu).1]
  fin := always_ne_top
  le := haM
  even := units_below hw
  above := units_above hw
  mid := units_finite al M

omit hw in
/-- The time under watch is not all at one moment, if there is any. -/
lemma units_var (h : ∀ u ∈ units, u.Legal) (hs : ∃ u ∈ units, u.Seen) (c : ℝ) : ¬(fun x : ℝ => x) =ᵐ[watch units] fun _ => c := by
  obtain ⟨u, hu, hlt⟩ := hs
  intro he
  have k1 : watch units {x : ℝ | ¬x = c} = 0 := ae_iff.mp he
  have k2 := le_antisymm ((one_le_watch hu) {x : ℝ | ¬x = c} |>.trans k1.le) (by simp)
  rw [smul_apply, smul_eq_mul, mul_eq_zero, ENNReal.ofReal_eq_zero] at k2
  have k3 : volume.restrict u.stretch {x : ℝ | ¬x = c} = 0 := k2.resolve_left (by linarith [(h u hu).1])
  have k4 : volume.restrict u.stretch {x : ℝ | x = c} = 0 := le_antisymm ((Measure.restrict_apply_le _ _).trans (by simp)) (by simp)
  have k5 : volume.restrict u.stretch Set.univ = 0 :=
    le_antisymm ((measure_mono (show Set.univ ⊆ {x : ℝ | ¬x = c} ∪ {x : ℝ | x = c} from fun x _ => (em (x = c)).symm)).trans
      ((measure_union_le _ _).trans (by rw [k3, k4, add_zero]))) (by simp)
  rw [Measure.restrict_apply_univ] at k5
  unfold Watchee.stretch at k5
  split at k5
  · rw [Real.volume_Iio] at k5; exact absurd k5 (by simp)
  · next a e =>
    rw [Real.volume_Ioo, ENNReal.ofReal_eq_zero] at k5
    linarith [hlt a e]

/-- All units entered late. -/
theorem units_inside (h : ∀ u ∈ units, u.Legal) (hlate : ∀ u ∈ units, u.a ≠ none) (hs : ∃ u ∈ units, u.Seen) : Inside (watch units) al M where
  fin := by
    refine ⟨?_⟩
    have key : ∀ l : List Watchee, (∀ u ∈ l, u ∈ units) → watch l Set.univ < ⊤ := by
      intro l
      induction l with
      | nil => intro _; simp [watch]
      | cons u l ih =>
        intro hl
        rw [watch_cons, add_apply, smul_apply, smul_eq_mul, Measure.restrict_apply_univ]
        refine ENNReal.add_lt_top.mpr ⟨ENNReal.mul_lt_top ENNReal.ofReal_lt_top ?_, ih fun r hr => hl r (List.mem_cons_of_mem _ hr)⟩
        unfold Watchee.stretch; split
        · next e => exact absurd e (hlate u (hl u List.mem_cons_self))
        · rw [Real.volume_Ioo]; exact ENNReal.ofReal_lt_top
    exact key units fun _ h => h
  low := by
    have z : always units = 0 := by
      unfold always
      refine List.sum_eq_zero fun x hx => ?_
      obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hx
      exact ite_eq_right (hlate u hu)
    have k := units_below hw
    rw [z, zero_smul, Measure.restrict_eq_zero] at k
    exact ae_iff.mpr (by simp only [not_le]; exact k)
  high := ae_iff.mpr (by simp only [not_le]; exact units_above hw)
  var := units_var h hs

omit hw in
/-- There is weight up to the last end of a watch. -/
lemma units_reach (h : ∀ u ∈ units, u.Legal) {u : Watchee} (hu : u ∈ units) (hlt : u.Seen) {x : ℝ} (hx : x < u.t) : watch units (Set.Ioi x) ≠ 0 := by
  intro h0
  have k2 := le_antisymm ((one_le_watch hu) (Set.Ioi x) |>.trans h0.le) (by simp)
  rw [smul_apply, smul_eq_mul, mul_eq_zero, ENNReal.ofReal_eq_zero, Measure.restrict_apply measurableSet_Ioi] at k2
  have k3 := k2.resolve_left (by linarith [(h u hu).1])
  unfold Watchee.stretch at k3
  split at k3
  · have : Set.Ioi x ∩ Set.Iio u.t = Set.Ioo x u.t := rfl
    rw [this, Real.volume_Ioo, ENNReal.ofReal_eq_zero] at k3; linarith
  · next a e =>
    have hlt := hlt a e
    have : Set.Ioo (max x a) u.t ⊆ Set.Ioi x ∩ Set.Ioo a u.t := fun y hy => ⟨(le_max_left _ _).trans_lt hy.1, (le_max_right _ _).trans_lt hy.1, hy.2⟩
    have k4 := le_antisymm ((measure_mono this).trans k3.le) (by simp)
    rw [Real.volume_Ioo, ENNReal.ofReal_eq_zero] at k4
    have := max_lt hx hlt
    linarith

end Ends

lemma failures_pos {units : List Watchee} (h : ∀ u ∈ units, u.Legal) (hd : ∃ u ∈ units, u.failed = true) : 0 < failures units := by
  obtain ⟨u, hu, e⟩ := hd
  have k : (if u.failed then u.n else 0) ≤ failures units := List.single_le_sum (fun x hx => by
    obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hx
    split_ifs
    exacts [(h v hv).1.le, le_rfl]) _ (List.mem_map_of_mem hu)
  rw [ite_eq_left e] at k
  exact (h u hu).1.trans_le k

/-- `Between` holds for some ends. -/
lemma between_exists (units : List Watchee) : ∃ al M, al < M ∧ Between units al M := by
  induction units with
  | nil => exact ⟨0, 1, one_pos, fun _ h => absurd h List.not_mem_nil⟩
  | cons u units ih =>
    obtain ⟨al, M, h1, h2⟩ := ih
    refine ⟨min al (min u.t (u.a.getD 0)), max M u.t, (min_le_left _ _).trans_lt (h1.trans_le (le_max_left _ _)), fun v hv hs => ?_⟩
    rcases List.mem_cons.mp hv with rfl | hv
    · refine ⟨le_max_right _ _, (min_le_right _ _).trans (min_le_left _ _), fun a e => (min_le_right _ _).trans ((min_le_right _ _).trans ?_)⟩
      rw [e]; exact le_rfl
    · obtain ⟨k1, k2, k3⟩ := h2 v hv hs
      exact ⟨k1.trans (le_max_left _ _), (min_le_left _ _).trans k2, fun a h => (min_le_left _ _).trans (k3 a h)⟩

end Surpyval.LateUnits

#print axioms Surpyval.LateUnits.units_tail
#print axioms Surpyval.LateUnits.units_inside
#print axioms Surpyval.LateUnits.whole_units
