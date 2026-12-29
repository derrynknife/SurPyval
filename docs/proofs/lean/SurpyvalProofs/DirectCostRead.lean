import SurpyvalProofs.DirectCostStart

/-!
# Every age has to be read

Theorem 2 of `docs/proofs/direct_method_its_cost.rst`. A method asks for rows, one after the other, each time as it likes by what it has read, and then gives a shape. What it does with the numbers in
between costs nothing here, and can be anything. If its answer is always within a share `ε < 1` of the best shape, it reads all rows on all data; and if it draws random numbers and is within that share
with a chance of `1 - δ`, it reads each row with a chance of `1 - 2 δ` at least.
-/

open Real Set Finset Filter Topology MeasureTheory
open scoped ENNReal

namespace Surpyval.DirectCost

/-! ## Methods -/

/-- A row: the age, the count, and whether it is a failure. -/
abbrev OneRow := ℝ × ℝ × Bool

/-- What a method can do on `m` rows: give its answer, or ask for a row and go on by what it says. -/
inductive Method (m : ℕ) where
  | answer (b : ℝ) : Method m
  | ask (i : Fin m) (go : OneRow → Method m) : Method m

namespace Method
variable {m : ℕ}

/-- The answer on the rows `d`. -/
def run (d : Fin m → OneRow) : Method m → ℝ
  | answer b => b
  | ask i go => (go (d i)).run d

/-- The rows that it reads on them. -/
def reads (d : Fin m → OneRow) : Method m → Finset (Fin m)
  | answer _ => ∅
  | ask i go => insert i ((go (d i)).reads d)

/-- A row that is not read can be any other: the method does not see it. -/
lemma same (d d' : Fin m → OneRow) (i : Fin m) (h : ∀ j, j ≠ i → d' j = d j) : ∀ A : Method m, i ∉ A.reads d → A.run d' = A.run d ∧ A.reads d' = A.reads d
  | answer _, _ => ⟨rfl, rfl⟩
  | ask j go, hi => by
    simp only [reads, Finset.mem_insert, not_or] at hi
    have e : d' j = d j := h j (Ne.symm hi.1)
    obtain ⟨h1, h2⟩ := same d d' i h (go (d j)) hi.2
    simp only [run, reads, e]
    exact ⟨h1, by rw [h2]⟩

end Method

/-! ## Data, and moving one age -/

section Data

variable {m : ℕ}

/-- The columns of the rows. -/
def ages (d : Fin m → OneRow) (i : Fin m) : ℝ := (d i).1
def counts (d : Fin m → OneRow) (i : Fin m) : ℝ := (d i).2.1
def fails (d : Fin m → OneRow) (i : Fin m) : Bool := (d i).2.2

/-- Data as in Theorem 1: ages and counts above 0, a failure, and the largest age above the (log) mean one of the failures. -/
structure Good (d : Fin m → OneRow) : Prop where
  age : ∀ i, 0 < ages d i
  count : ∀ i, 0 < counts d i
  failure : ∃ i, fails d i = true
  above : ∃ i, 0 < logAge (ages d) (counts d) (fails d) i

/-- `b` is the best shape for the data. -/
def BestShape (d : Fin m → OneRow) (b : ℝ) : Prop := ∃ a, IsBest (startRows (ages d) (counts d) (fails d)) a b

/-- There is one best shape on such data. -/
lemma one_best {d : Fin m → OneRow} (h : Good d) : ∃! b, BestShape d b := by
  have hn := h.count
  have hD' : (failed (fails d)).Nonempty := by obtain ⟨i, hi⟩ := h.failure; exact ⟨i, by simp [failed, hi]⟩
  have hM : ∃ i ∈ (Finset.univ : Finset (Fin m)), 0 < centred (failed (fails d)) (counts d) (ages d) i := by obtain ⟨i, hi⟩ := h.above; exact ⟨i, Finset.mem_univ i, hi⟩
  have ex : ∃ a b, IsBest (startRows (ages d) (counts d) (fails d)) a b := by
    refine (running_best_exists_iff (S := Finset.univ) (D := failed (fails d)) (n := counts d) (x := ages d) (Finset.subset_univ _) hD' (fun i _ => hn i) (fun i _ => h.age i)).mpr ?_
    rintro ⟨t, h1, h2⟩
    obtain ⟨i, -, hi⟩ := hM
    have hr : 0 < ∑ i ∈ failed (fails d), counts d i := sum_pos (fun i _ => hn i) hD'
    have e : meanLogX (failed (fails d)) (counts d) (ages d) = log t := by
      unfold meanLogX
      rw [sum_congr rfl fun i hi => by rw [h1 i hi], ← sum_mul]; field_simp
    unfold centred at hi
    rw [e] at hi
    linarith [log_le_log (h.age i) (h2 i (Finset.mem_univ i))]
  obtain ⟨a, b, hb⟩ := ex
  refine ⟨b, ⟨a, hb⟩, ?_⟩
  rintro b' ⟨a', hb'⟩
  obtain ⟨-, p1, r1⟩ := best_root hn h.age h.failure hb
  obtain ⟨-, p2, r2⟩ := best_root hn h.age h.failure hb'
  exact (running_root (S := Finset.univ) (n := counts d) (u := logAge (ages d) (counts d) (fails d)) (fun i _ => hn i) hM).unique ⟨p2, r2⟩ ⟨p1, r1⟩

lemma best_pos {d : Fin m → OneRow} (h : Good d) {b : ℝ} (hb : BestShape d b) : 0 < b := by
  obtain ⟨a, hb⟩ := hb; exact (best_root h.count h.age h.failure hb).2.1

/-- The best shape is at most `(1 + log (N / n_j)) / u_j`, for every row `j` with `u_j > 0`. -/
lemma best_le {d : Fin m → OneRow} (h : Good d) {b : ℝ} (hb : BestShape d b) {j : Fin m} (hj : 0 < logAge (ages d) (counts d) (fails d) j) :
    b ≤ (1 + log ((∑ i, counts d i) / counts d j)) / logAge (ages d) (counts d) (fails d) j := by
  obtain ⟨a, hb⟩ := hb
  obtain ⟨-, p1, r1⟩ := best_root h.count h.age h.failure hb
  have hn := h.count
  have hnj := hn j
  set u := logAge (ages d) (counts d) (fails d)
  set n := counts d
  set N := ∑ i, n i
  rw [le_div_iff₀ hj]
  set w := b * u j
  have k1 : n j * (exp w * (w - 1)) + n j ≤ N := by
    have e : ∑ i, (n i * (exp (b * u i) * (b * u i - 1)) + n i) = shapeP Finset.univ n u b + N := sum_add_distrib
    rw [r1, zero_add] at e
    rw [← e]
    exact single_le_sum (f := fun i => n i * (exp (b * u i) * (b * u i - 1)) + n i)
      (fun i hi => by linarith [term_low (S := Finset.univ) (n := n) (u := u) (fun i _ => hn i) hi b]) (Finset.mem_univ j)
  have hR : 1 ≤ N / n j := by rw [le_div_iff₀ hnj, one_mul]; exact single_le_sum (fun i _ => (hn i).le) (Finset.mem_univ j)
  set R := N / n j
  have k2 : exp w * (w - 1) ≤ R - 1 := by
    have : n j * R = N := mul_div_cancel₀ _ hnj.ne'
    exact le_of_mul_le_mul_left (by linarith) hnj
  have hR0 : 0 < R := by linarith
  by_contra hcon
  have hw := not_le.mp hcon
  have hl : 0 ≤ log R := log_nonneg hR
  have k3 : R < exp w := by rw [← exp_log hR0]; exact exp_lt_exp.mpr (by linarith)
  have k4 := one_sub_inv_le_log_of_pos hR0
  have k5 : R - 1 ≤ R * log R := by
    have := mul_le_mul_of_nonneg_left k4 hR0.le
    rwa [mul_sub, mul_one, mul_inv_cancel₀ hR0.ne'] at this
  have k6 : R * log R < exp w * (w - 1) := by nlinarith
  linarith

/-- The data with the log age of row `i` at `t`. -/
noncomputable def moved (d : Fin m → OneRow) (i : Fin m) (t : ℝ) : Fin m → OneRow := Function.update d i (exp t, (d i).2)

lemma moved_same (d : Fin m → OneRow) (i : Fin m) (t : ℝ) (j : Fin m) (hj : j ≠ i) : moved d i t j = d j := Function.update_of_ne hj _ _

lemma moved_counts (d : Fin m → OneRow) (i : Fin m) (t : ℝ) : counts (moved d i t) = counts d := by
  funext k; by_cases h : k = i
  · subst h; simp [moved, counts]
  · simp [counts, moved_same d i t k h]

lemma moved_fails (d : Fin m → OneRow) (i : Fin m) (t : ℝ) : fails (moved d i t) = fails d := by
  funext k; by_cases h : k = i
  · subst h; simp [moved, fails]
  · simp [fails, moved_same d i t k h]

lemma moved_age (d : Fin m → OneRow) (i : Fin m) (t : ℝ) : ages (moved d i t) i = exp t := by simp [moved, ages]

lemma moved_ages (d : Fin m → OneRow) (i : Fin m) (t : ℝ) {k : Fin m} (h : k ≠ i) : ages (moved d i t) k = ages d k := by simp [ages, moved_same d i t k h]

/-- The log ages after the move: the mean one of the failures is a line in `t`. -/
lemma moved_mean (d : Fin m → OneRow) (i : Fin m) (t : ℝ) : meanLogX (failed (fails d)) (counts d) (ages (moved d i t)) =
    ((if fails d i then counts d i else 0) * t + ∑ k ∈ Finset.univ.erase i, if fails d k then counts d k * log (ages d k) else 0) / ∑ k ∈ failed (fails d), counts d k := by
  unfold meanLogX
  congr 1
  unfold failed
  rw [Finset.sum_filter, ← Finset.add_sum_erase _ _ (Finset.mem_univ i), moved_age, log_exp]
  congr 1
  · split_ifs <;> simp
  · exact sum_congr rfl fun k hk => by rw [moved_ages d i t (Finset.ne_of_mem_erase hk)]

/-- **One age decides**: with the other rows, and the count and the kind of row `i`, left as they are, its age can be moved so that the best shape is as near to 0 as one likes. If a failure is in another
row this is so for every late enough age, and else for every early enough one. -/
theorem one_age_decides (hm : 2 ≤ m) {d : Fin m → OneRow} (h : Good d) (i : Fin m) {e : ℝ} (he : 0 < e) :
    ((∃ j, j ≠ i ∧ fails d j = true) → ∀ᶠ t in atTop, Good (moved d i t) ∧ ∀ b, BestShape (moved d i t) b → b < e) ∧
      ((∀ j, j ≠ i → fails d j = false) → ∀ᶠ t in atBot, Good (moved d i t) ∧ ∀ b, BestShape (moved d i t) b → b < e) := by
  have hn := h.count
  have hr : 0 < ∑ k ∈ failed (fails d), counts d k := sum_pos (fun i _ => hn i) (by obtain ⟨i, hi⟩ := h.failure; exact ⟨i, by simp [failed, hi]⟩)
  -- it is enough that some `u` goes to infinity
  have enough : ∀ (l : Filter ℝ) (j : Fin m), Tendsto (fun t => logAge (ages (moved d i t)) (counts (moved d i t)) (fails (moved d i t)) j) l atTop →
      ∀ᶠ t in l, Good (moved d i t) ∧ ∀ b, BestShape (moved d i t) b → b < e := by
    intro l j hj
    set c := 1 + log ((∑ k, counts d k) / counts d j)
    filter_upwards [hj.eventually_gt_atTop 0, hj.eventually_gt_atTop (c / e)] with t h1 h2
    have G : Good (moved d i t) := by
      refine ⟨fun k => ?_, by rw [moved_counts]; exact hn, by rw [moved_fails]; exact h.failure, ⟨j, h1⟩⟩
      by_cases hk : k = i
      · subst hk; rw [moved_age]; exact exp_pos t
      · rw [moved_ages d i t hk]; exact h.age k
    refine ⟨G, fun b hb => (best_le G hb h1).trans_lt ?_⟩
    rw [moved_counts] at h1 h2 ⊢
    rw [div_lt_iff₀ h1]
    rw [div_lt_iff₀ he] at h2
    linarith
  constructor
  · rintro ⟨j, hji, hj⟩
    refine enough atTop i ?_
    set r := ∑ k ∈ failed (fails d), counts d k
    set ri := if fails d i then counts d i else 0 with hri
    have lt : ri < r := by
      have hj' : j ∈ failed (fails d) := by simp [failed, hj]
      by_cases hi : fails d i = true
      · rw [hri, if_pos hi]
        have : ∑ k ∈ ({i, j} : Finset (Fin m)), counts d k ≤ r := sum_le_sum_of_subset_of_nonneg (by
          intro k hk; simp only [Finset.mem_insert, Finset.mem_singleton] at hk
          rcases hk with rfl | rfl
          exacts [by simp [failed, hi], hj']) fun k _ _ => (hn k).le
        rw [Finset.sum_pair (Ne.symm hji)] at this
        linarith [hn j]
      · rw [hri, if_neg hi]; exact hr
    have line : ∀ t, logAge (ages (moved d i t)) (counts (moved d i t)) (fails (moved d i t)) i =
        (1 - ri / r) * t + -((∑ k ∈ Finset.univ.erase i, if fails d k then counts d k * log (ages d k) else 0) / r) := fun t => by
      rw [moved_counts, moved_fails]; unfold logAge centred
      rw [moved_mean, moved_age, log_exp]; ring
    simp only [line]
    refine tendsto_atTop_add_const_right _ _ (tendsto_id.const_mul_atTop ?_)
    rw [sub_pos, div_lt_one hr]; exact lt
  · intro none
    have hi : fails d i = true := by
      obtain ⟨k, hk⟩ := h.failure
      by_cases hki : k = i
      · rwa [← hki]
      · rw [none k hki] at hk; exact absurd hk (by simp)
    obtain ⟨j, hji⟩ : ∃ j : Fin m, j ≠ i := by
      haveI : Nontrivial (Fin m) := Fin.nontrivial_iff_two_le.mpr hm
      exact exists_ne i
    refine enough atBot j ?_
    have mean : ∀ t, meanLogX (failed (fails d)) (counts d) (ages (moved d i t)) = t := fun t => by
      have D : failed (fails d) = {i} := by
        ext k; by_cases hk : k = i
        · subst hk; simp [failed, hi]
        · simp [failed, none k hk, hk]
      unfold meanLogX
      rw [D, Finset.sum_singleton, Finset.sum_singleton, moved_age, log_exp]
      field_simp [(hn i).ne']
    have line : ∀ t, logAge (ages (moved d i t)) (counts (moved d i t)) (fails (moved d i t)) j = log (ages d j) + -t := fun t => by
      rw [moved_counts, moved_fails]; unfold logAge centred
      rw [mean, moved_ages d i t hji]; ring
    simp only [line]
    exact tendsto_atTop_add_const_left _ _ tendsto_neg_atBot_atTop

/-- A kind of data that has a best shape and stays of its kind when one age is moved far enough: late, or early if no other row has a failure. -/
structure Kind (C : (Fin m → OneRow) → Prop) : Prop where
  good : ∀ d, C d → Good d
  late : ∀ d, C d → ∀ i, (∃ j, j ≠ i ∧ fails d j = true) → ∀ᶠ t in atTop, C (moved d i t)
  early : ∀ d, C d → ∀ i, (∀ j, j ≠ i → fails d j = false) → ∀ᶠ t in atBot, C (moved d i t)

/-- All data as in Theorem 1 are such a kind. -/
lemma good_kind (hm : 2 ≤ m) : Kind (Good (m := m)) where
  good := fun _ h => h
  late := fun _ h i hj => ((one_age_decides hm h i one_pos).1 hj).mono fun _ h => h.1
  early := fun _ h i hj => ((one_age_decides hm h i one_pos).2 hj).mono fun _ h => h.1

/-- Complete samples with one unit at each of `m` different ages. -/
structure Complete (d : Fin m → OneRow) : Prop where
  age : ∀ i, 0 < ages d i
  one : ∀ i, counts d i = 1
  all : ∀ i, fails d i = true
  different : Function.Injective (ages d)

lemma complete_good (hm : 2 ≤ m) {d : Fin m → OneRow} (h : Complete d) : Good d := by
  have hn : ∀ i, 0 < counts d i := fun i => by rw [h.one]; exact one_pos
  haveI : Nontrivial (Fin m) := Fin.nontrivial_iff_two_le.mpr hm
  obtain ⟨p, q, hpq⟩ := exists_pair_ne (Fin m)
  refine ⟨h.age, hn, ⟨p, h.all p⟩, ?_⟩
  by_contra hcon
  push Not at hcon
  have hr : 0 < ∑ k ∈ failed (fails d), counts d k := sum_pos (fun i _ => hn i) ⟨p, by simp [failed, h.all p]⟩
  have z := (sum_eq_zero_iff_of_nonpos (s := failed (fails d)) (f := fun i => counts d i * centred (failed (fails d)) (counts d) (ages d) i)
    (fun i _ => mul_nonpos_of_nonneg_of_nonpos (hn i).le (hcon i))).mp (centred_sum hr.ne')
  have each : ∀ i, log (ages d i) = meanLogX (failed (fails d)) (counts d) (ages d) := fun i => by
    have := (mul_eq_zero.mp (z i (by simp [failed, h.all i]))).resolve_left (hn i).ne'
    unfold centred at this; linarith
  exact hpq (h.different (log_injOn_pos (h.age p) (h.age q) ((each p).trans (each q).symm)))

lemma complete_kind (hm : 2 ≤ m) : Kind (Complete (m := m)) where
  good := fun _ h => complete_good hm h
  late := fun d h i _ => by
    have far : ∀ᶠ t in atTop, ∀ k, log (ages d k) < t := eventually_all.mpr fun k => eventually_gt_atTop _
    filter_upwards [far] with t ht
    refine ⟨fun k => ?_, by rw [moved_counts]; exact h.one, by rw [moved_fails]; exact h.all, fun a b hab => ?_⟩
    · by_cases hk : k = i
      · subst hk; rw [moved_age]; exact exp_pos t
      · rw [moved_ages d i t hk]; exact h.age k
    · have ne : ∀ k, k ≠ i → ages d k ≠ exp t := fun k _ e => by have := ht k; rw [e, log_exp] at this; exact lt_irrefl _ this
      by_cases ha : a = i <;> by_cases hb : b = i
      · rw [ha, hb]
      · rw [ha, moved_age, moved_ages d i t hb] at hab; exact absurd hab.symm (ne b hb)
      · rw [hb, moved_age, moved_ages d i t ha] at hab; exact absurd hab (ne a ha)
      · rw [moved_ages d i t ha, moved_ages d i t hb] at hab; exact h.different hab
  early := fun d h i none => by
    haveI : Nontrivial (Fin m) := Fin.nontrivial_iff_two_le.mpr hm
    obtain ⟨j, hj⟩ := exists_ne i
    have := none j hj; rw [h.all j] at this; exact absurd this (by simp)

/-- The answer `b` is within a share `ε` of the best shape. -/
def Within (ε : ℝ) (d : Fin m → OneRow) (b : ℝ) : Prop := ∀ bs, BestShape d bs → (1 - ε) * bs ≤ b ∧ b ≤ (1 + ε) * bs

variable {C : (Fin m → OneRow) → Prop} {ε : ℝ}

/-- For every data and every row there are other data that differ in that row alone, and no answer is within the share for both. -/
lemma two_data (hm : 2 ≤ m) (hC : Kind C) (hε : 0 < ε) (hε1 : ε < 1) {d : Fin m → OneRow} (hd : C d) (i : Fin m) :
    ∃ d', C d' ∧ (∀ j, j ≠ i → d' j = d j) ∧ ∀ b, ¬(Within ε d b ∧ Within ε d' b) := by
  have G := hC.good d hd
  obtain ⟨bs, hbs, -⟩ := one_best G
  have p := best_pos G hbs
  have he : 0 < (1 - ε) * bs / (1 + ε) := div_pos (mul_pos (by linarith) p) (by linarith)
  have fin : ∀ t, C (moved d i t) → (Good (moved d i t) ∧ ∀ b, BestShape (moved d i t) b → b < (1 - ε) * bs / (1 + ε)) →
      ∃ d', C d' ∧ (∀ j, j ≠ i → d' j = d j) ∧ ∀ b, ¬(Within ε d b ∧ Within ε d' b) := by
    rintro t c ⟨g, small⟩
    refine ⟨moved d i t, c, moved_same d i t, fun b hb => ?_⟩
    obtain ⟨b', hb', -⟩ := one_best g
    have k1 := (hb.1 bs hbs).1
    have k2 := (hb.2 b' hb').2
    have k3 := small b' hb'
    rw [lt_div_iff₀ (by linarith)] at k3
    linarith
  by_cases h : ∃ j, j ≠ i ∧ fails d j = true
  · obtain ⟨t, h1, h2⟩ := ((hC.late d hd i h).and ((one_age_decides hm G i he).1 h)).exists
    exact fin t h1 h2
  · push Not at h
    have h' : ∀ j, j ≠ i → fails d j = false := fun j hj => by simpa using h j hj
    obtain ⟨t, h1, h2⟩ := ((hC.early d hd i h').and ((one_age_decides hm G i he).2 h')).exists
    exact fin t h1 h2

/-- **Theorem 2 (a)** for any such kind of data: a method whose answer is always within a share `ε < 1` of the best shape reads every row, on all data. -/
theorem reads_all (hm : 2 ≤ m) (hC : Kind C) (hε : 0 < ε) (hε1 : ε < 1) {A : Method m} (hA : ∀ d, C d → Within ε d (A.run d)) {d : Fin m → OneRow} (hd : C d) :
    A.reads d = Finset.univ := by
  by_contra hne
  obtain ⟨i, hi⟩ : ∃ i, i ∉ A.reads d := by
    by_contra hcon; push Not at hcon; exact hne (Finset.eq_univ_iff_forall.mpr hcon)
  obtain ⟨d', hd', same, no⟩ := two_data hm hC hε hε1 hd i
  have e := (Method.same d d' i same A hi).1
  exact no (A.run d) ⟨hA d hd, by rw [← e]; exact hA d' hd'⟩

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {A : Ω → Method m} {δ : ℝ≥0∞}

/-- **Theorem 2 (b)** for any such kind of data: a method that draws random numbers `ω`, and whose answer is outside the share with a chance of at most `δ` on each data set, reads each row with a chance of at
least `1 - 2 δ`. -/
theorem reads_likely (hm : 2 ≤ m) (hC : Kind C) (hε : 0 < ε) (hε1 : ε < 1) (hA : ∀ d, C d → P {ω | ¬Within ε d ((A ω).run d)} ≤ δ) {d : Fin m → OneRow} (hd : C d)
    (i : Fin m) : 1 - 2 * δ ≤ P {ω | i ∈ (A ω).reads d} := by
  obtain ⟨d', hd', same, no⟩ := two_data hm hC hε hε1 hd i
  have sub : {ω | i ∈ (A ω).reads d}ᶜ ⊆ {ω | ¬Within ε d ((A ω).run d)} ∪ {ω | ¬Within ε d' ((A ω).run d')} := by
    intro ω hω
    have e := (Method.same d d' i same (A ω) hω).1
    by_contra hcon
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_not] at hcon
    exact no _ ⟨hcon.1, by rw [← e]; exact hcon.2⟩
  have k : P {ω | i ∈ (A ω).reads d}ᶜ ≤ 2 * δ := by
    refine (measure_mono sub).trans ((measure_union_le _ _).trans ?_)
    rw [two_mul]; exact add_le_add (hA d hd) (hA d' hd')
  rw [tsub_le_iff_right]
  calc 1 = P ({ω | i ∈ (A ω).reads d} ∪ {ω | i ∈ (A ω).reads d}ᶜ) := by rw [Set.union_compl_self]; exact measure_univ.symm
    _ ≤ _ := (measure_union_le _ _).trans (by gcongr)

/-- **Theorem 2 (b), the mean**: at least `(1 - 2 δ) n` rows. -/
theorem reads_mean (hm : 2 ≤ m) (hC : Kind C) (hε : 0 < ε) (hε1 : ε < 1) (hA : ∀ d, C d → P {ω | ¬Within ε d ((A ω).run d)} ≤ δ) {d : Fin m → OneRow} (hd : C d)
    (hmeas : ∀ i, MeasurableSet {ω | i ∈ (A ω).reads d}) : (1 - 2 * δ) * m ≤ ∫⁻ ω, ((A ω).reads d).card ∂P := by
  have e : ∀ ω, (((A ω).reads d).card : ℝ≥0∞) = ∑ i, {ω | i ∈ (A ω).reads d}.indicator 1 ω := fun ω => by
    simp [Set.indicator_apply]
  simp only [e]
  rw [lintegral_finsetSum _ fun i _ => measurable_one.indicator (hmeas i)]
  calc (1 - 2 * δ) * m = ∑ _i : Fin m, (1 - 2 * δ) := by simp [mul_comm]
    _ ≤ _ := sum_le_sum fun i _ => by rw [lintegral_indicator_one (hmeas i)]; exact reads_likely hm hC hε hε1 hA hd i

/-- **Theorem 2** of direct_method_its_cost.rst, on data as in Theorem 1 with two rows or more: (a) all rows are read; (b) each with a chance of at least `1 - 2 δ`. -/
theorem theorem_two (hm : 2 ≤ m) (hε : 0 < ε) (hε1 : ε < 1) :
    (∀ A : Method m, (∀ d, Good d → Within ε d (A.run d)) → ∀ d, Good d → A.reads d = Finset.univ) ∧
      ∀ A : Ω → Method m, (∀ d, Good d → P {ω | ¬Within ε d ((A ω).run d)} ≤ δ) → ∀ d, Good d → ∀ i, 1 - 2 * δ ≤ P {ω | i ∈ (A ω).reads d} :=
  ⟨fun _ hA _ hd => reads_all hm (good_kind hm) hε hε1 hA hd, fun _ hA _ hd i => reads_likely hm (good_kind hm) hε hε1 hA hd i⟩

/-- The same for complete samples with one unit at each of `m` different ages, all the data that the method has to be right on being such samples. So at a fixed `ε` the work of Theorem 1 is within a constant times
`log log N` of the least there can be (`work_complete`). -/
theorem theorem_two_complete (hm : 2 ≤ m) (hε : 0 < ε) (hε1 : ε < 1) :
    (∀ A : Method m, (∀ d, Complete d → Within ε d (A.run d)) → ∀ d, Complete d → A.reads d = Finset.univ) ∧
      ∀ A : Ω → Method m, (∀ d, Complete d → P {ω | ¬Within ε d ((A ω).run d)} ≤ δ) → ∀ d, Complete d → ∀ i, 1 - 2 * δ ≤ P {ω | i ∈ (A ω).reads d} :=
  ⟨fun _ hA _ hd => reads_all hm (complete_kind hm) hε hε1 hA hd, fun _ hA _ hd i => reads_likely hm (complete_kind hm) hε hε1 hA hd i⟩

end Data

end Surpyval.DirectCost

#print axioms Surpyval.DirectCost.one_age_decides
#print axioms Surpyval.DirectCost.reads_mean
#print axioms Surpyval.DirectCost.theorem_two
#print axioms Surpyval.DirectCost.theorem_two_complete
