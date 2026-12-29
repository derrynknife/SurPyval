import SurpyvalProofs.SemiparametricIntervals

/-!
# Proportional hazards with a free baseline: late entry, failures at known ages

**Theorem 2** of `docs/proofs/semiparametric.rst`.

There are `m` ages in order, among them every age of failure. A unit (`LateRow`) entered after the first `start` of them, ran through the next up to `stop`, and then failed at the age `stop` or was still running. The baseline has the chance `a j` to live past age `j` at the
hazard ratio 1, `a j = exp (-d j)`: 1 where the hazard does not rise, 0 for an infinite rise, which is allowed only where no unit enters later.

* `late_only_at_failures`: a rise at an age without a failure helps no row;
* `late_none`: **(a)**; `late_best_iff`: **(b)**; `late_no_lower_peak`: **(c)**;
* `late_one_best`, `late_climb`: there is one best answer exactly if no direction but 0 is level, and the climb of Lemma B arrives.
-/

open Real Finset
open scoped Matrix

namespace Surpyval.SemiparametricLateEntry

open SemiparametricLemmas GeneralLogConcave

variable {p m : ℕ} {ι : Type*} [Fintype ι]

/-! ## The data and the likelihood -/

/-- `n` units with the covariates `z`: they entered after `start` of the ages, ran through those up to `stop`, and then failed at the age `stop`, or were still running. -/
structure LateRow (p : ℕ) where
  start : ℕ
  stop : ℕ
  failed : Bool
  z : Fin p → ℝ
  n : ℝ

/-- The units ran through age `j`. -/
def LateRow.Ran (r : LateRow p) (j : Fin m) : Prop := r.start ≤ j ∧ (j : ℕ) < r.stop

/-- They failed at age `j`. -/
def LateRow.FailsAt (r : LateRow p) (j : Fin m) : Prop := r.failed ∧ r.stop = j

/-- They entered after age `j`. -/
def LateRow.After (r : LateRow p) (j : Fin m) : Prop := (j : ℕ) < r.start

instance (r : LateRow p) (j : Fin m) : Decidable (r.Ran j) := inferInstanceAs (Decidable (_ ∧ _))
instance (r : LateRow p) (j : Fin m) : Decidable (r.FailsAt j) := inferInstanceAs (Decidable (_ ∧ _))
instance (r : LateRow p) (j : Fin m) : Decidable (r.After j) := inferInstanceAs (Decidable (_ < _))

/-- The rows that make sense: a weight above 0, the ages in order, and a failure at one of the ages. -/
def LateRow.Legal (m : ℕ) (r : LateRow p) : Prop := 0 < r.n ∧ r.start ≤ r.stop ∧ (r.failed → r.stop < m)

/-- The chance of what is known, given that the unit had not failed when it entered: to live past the ages that it ran through, and to fail at its last. -/
noncomputable def LateRow.chance (r : LateRow p) (β : Fin p → ℝ) (a : Fin m → ℝ) : ℝ :=
  ∏ j, (if r.Ran j then a j ^ exp (β ⬝ᵥ r.z) else 1) * if r.FailsAt j then 1 - a j ^ exp (β ⬝ᵥ r.z) else 1

/-- The baselines: chances, and an infinite rise only where no unit enters later. -/
def Base (D : ι → LateRow p) (a : Fin m → ℝ) : Prop := ∀ j, 0 ≤ a j ∧ a j ≤ 1 ∧ (a j = 0 → ∀ i, ¬(D i).After j)

/-- The log-likelihood. -/
noncomputable def lateLik (D : ι → LateRow p) (β : Fin p → ℝ) (a : Fin m → ℝ) : ℝ := ∑ i, (D i).n * log ((D i).chance β a)

/-- Coefficients and a baseline at which no row has the chance 0. -/
def Fine (D : ι → LateRow p) (β : Fin p → ℝ) (a : Fin m → ℝ) : Prop := Base D a ∧ ∀ i, 0 < (D i).chance β a

/-- A best answer. -/
def BestLate (D : ι → LateRow p) (β : Fin p → ℝ) (a : Fin m → ℝ) : Prop := Fine D β a ∧ ∀ β' (a' : Fin m → ℝ), Fine D β' a' → lateLik D β' a' ≤ lateLik D β a

/-- An age at which some unit failed, and one that some unit ran through. -/
def Fails (D : ι → LateRow p) (j : Fin m) : Prop := ∃ i, (D i).FailsAt j
def Through (D : ι → LateRow p) (j : Fin m) : Prop := ∃ i, (D i).Ran j

/-! ## Factor by factor -/

/-- What age `j` puts into a row's chance. -/
noncomputable def LateRow.factor (r : LateRow p) (β : Fin p → ℝ) (j : Fin m) (x : ℝ) : ℝ :=
  (if r.Ran j then x ^ exp (β ⬝ᵥ r.z) else 1) * if r.FailsAt j then 1 - x ^ exp (β ⬝ᵥ r.z) else 1

lemma chance_eq (r : LateRow p) (β : Fin p → ℝ) (a : Fin m → ℝ) : r.chance β a = ∏ j, r.factor β j (a j) := rfl

omit [Fintype ι] in
lemma not_both (r : LateRow p) (j : Fin m) : ¬(r.Ran j ∧ r.FailsAt j) := fun h => absurd h.1.2 (by rw [h.2.2]; exact lt_irrefl _)

lemma factor_nonneg (r : LateRow p) (β : Fin p → ℝ) (j : Fin m) {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) : 0 ≤ r.factor β j x ∧ r.factor β j x ≤ 1 := by
  have a0 := rpow_nonneg h0 (exp (β ⬝ᵥ r.z))
  have a1 := rpow_le_one h0 h1 (exp_pos (β ⬝ᵥ r.z)).le
  unfold LateRow.factor
  split_ifs <;> constructor <;> nlinarith

omit [Fintype ι] in
/-- **Before Theorem 2**: at an age without a failure no rise of the hazard is at least as good for every row, whatever the coefficients. -/
theorem late_only_at_failures (D : ι → LateRow p) (β : Fin p → ℝ) {a : Fin m → ℝ} (ha : Base D a) {b : Fin m → ℝ} (hb : ∀ j, Fails D j → b j = a j) (hb' : ∀ j, ¬Fails D j → b j = 1) (i : ι) :
    (D i).chance β a ≤ (D i).chance β b := by
  rw [chance_eq, chance_eq]
  refine prod_le_prod₀ (fun j _ => (factor_nonneg _ β j (ha j).1 (ha j).2.1).1) fun j _ => ?_
  by_cases h : Fails D j
  · rw [hb j h]
  · rw [hb' j h]
    have h1 : ¬(D i).FailsAt j := fun h1 => h ⟨i, h1⟩
    have h2 := rpow_le_one (ha j).1 (ha j).2.1 (exp_pos (β ⬝ᵥ (D i).z)).le
    simp only [LateRow.factor, h1, ite_false, mul_one, one_rpow]
    split_ifs
    · exact h2
    · exact le_rfl

/-- **Theorem 2 (a)** of semiparametric.rst: if no unit ran through some failure age and a unit entered after it, there is no best answer. -/
theorem late_none {D : ι → LateRow p} (hD : ∀ i, (D i).Legal m) {j : Fin m} (hf : Fails D j) (ht : ¬Through D j) (he : ∃ i, (D i).After j) : ¬∃ β a, BestLate (m := m) D β a := by
  classical
  rintro ⟨β, a, ⟨hb, pos⟩, best⟩
  have h0 : 0 < a j := lt_of_le_of_ne (hb j).1 fun h => by obtain ⟨i, hi⟩ := he; exact (hb j).2.2 h.symm i hi
  set a' := Function.update a j (a j / 2)
  have hb' : Base D a' := fun k => by
    by_cases hk : k = j
    · subst hk; simp only [a', Function.update_self]; exact ⟨by positivity, by linarith [(hb k).2.1], fun h => absurd h (by positivity)⟩
    · simp only [a', Function.update_of_ne hk]; exact hb k
  have grow : ∀ i, ((D i).chance β a ≤ (D i).chance β a') ∧ ((D i).FailsAt j → (D i).chance β a < (D i).chance β a') := fun i => by
    have hs : ∀ x : Fin m → ℝ, (D i).chance β x = (D i).factor β j (x j) * ∏ k ∈ univ.erase j, (D i).factor β k (x k) := fun x => (mul_prod_erase univ (fun k => (D i).factor β k (x k)) (mem_univ j)).symm
    have e : ∏ k ∈ univ.erase j, (D i).factor β k (a' k) = ∏ k ∈ univ.erase j, (D i).factor β k (a k) := prod_congr rfl fun k hk => by simp only [a', Function.update_of_ne (ne_of_mem_erase hk)]
    have hp := pos i
    rw [hs] at hp
    have f0 := (factor_nonneg (D i) β j (hb j).1 (hb j).2.1).1
    have p0 : 0 < ∏ k ∈ univ.erase j, (D i).factor β k (a k) := pos_of_mul_pos_right hp f0
    have nr : ¬(D i).Ran j := fun h => ht ⟨i, h⟩
    have lt : (a j / 2) ^ exp (β ⬝ᵥ (D i).z) < a j ^ exp (β ⬝ᵥ (D i).z) := rpow_lt_rpow (by positivity) (by linarith) (exp_pos _)
    rw [hs, hs, e]
    simp only [a', Function.update_self, LateRow.factor, nr, ite_false, one_mul]
    constructor
    · refine mul_le_mul_of_nonneg_right ?_ p0.le
      split_ifs
      · linarith
      · exact le_rfl
    · intro h
      simp only [h, ite_true]
      exact mul_lt_mul_of_pos_right (by linarith) p0
  have hy : Fine D β a' := ⟨hb', fun i => (pos i).trans_le (grow i).1⟩
  obtain ⟨i, hi⟩ := hf
  exact absurd (best _ _ hy) (not_le.2 (sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left (log_le_log (pos i) (grow i).1) (hD i).1.le) ⟨i, mem_univ i, mul_lt_mul_of_pos_left (log_lt_log (pos i) ((grow i).2 hi)) (hD i).1⟩))

/-! ## The ages that count -/

/-- The ages that remain: a unit failed there, and one ran through. -/
abbrev Left (D : ι → LateRow p) (m : ℕ) := {j : Fin m // Fails D j ∧ Through D j}

/-- The parameters: the coefficients, and the logs `η j` of the rises. -/
abbrev Par (D : ι → LateRow p) (m : ℕ) := (Fin p → ℝ) × (Left D m → ℝ)

/-- The baseline: `exp (-exp η)` at the ages that remain, an infinite rise at a failure age that no unit ran through, and none elsewhere. -/
noncomputable def base (D : ι → LateRow p) (η : Left D m → ℝ) (j : Fin m) : ℝ := by
  classical exact if h : Fails D j ∧ Through D j then exp (-exp (η ⟨j, h⟩)) else if Fails D j then 0 else 1

/-- The parts: a unit and an age that it ran through, or failed at. -/
abbrev Parts (D : ι → LateRow p) (m : ℕ) := {q : ι × Left D m // (D q.1).Ran q.2.1 ∨ (D q.1).FailsAt q.2.1}

noncomputable instance (D : ι → LateRow p) : Fintype (Left D m) := by classical infer_instance
noncomputable instance (D : ι → LateRow p) : Fintype (Parts D m) := by classical infer_instance

/-- `s = η + β ⬝ z`. -/
noncomputable def score (D : ι → LateRow p) (q : ι × Left D m) : Par D m →ₗ[ℝ] ℝ where
  toFun x := x.2 q.2 + x.1 ⬝ᵥ (D q.1).z
  map_add' x y := by simp [add_dotProduct]; ring
  map_smul' c x := by simp [smul_dotProduct]; ring

noncomputable def scores (D : ι → LateRow p) : Par D m →ₗ[ℝ] (Parts D m → ℝ) := LinearMap.pi fun q => score D q.1

/-- The two functions: the log of the chance to live past an age, and to fail at it. -/
noncomputable def part (D : ι → LateRow p) (q : Parts D m) (s : ℝ) : ℝ := (D q.1.1).n * if (D q.1.1).Ran q.1.2.1 then -exp s else log (1 - exp (-exp s))

noncomputable def total (D : ι → LateRow p) (u : Parts D m → ℝ) : ℝ := ∑ q, part D q (u q)

omit [Fintype ι] in
lemma part_strict {D : ι → LateRow p} (hD : ∀ i, (D i).Legal m) (q : Parts D m) : StrictConcaveOn ℝ Set.univ (part D q) := by
  have hn := (hD q.1.1).1
  have h : StrictConcaveOn ℝ Set.univ fun s : ℝ => if (D q.1.1).Ran q.1.2.1 then -exp s else log (1 - exp (-exp s)) := by
    split_ifs
    · exact SemiparametricIntervals.running_strict
    · exact SemiparametricIntervals.found_strict
  refine ⟨h.1, fun x hx y hy hxy a b ha hb hab => ?_⟩
  have := mul_lt_mul_of_pos_left (h.2 hx hy hxy ha hb hab) hn
  simp only [part, smul_eq_mul] at this ⊢; linarith

omit [Fintype ι] in
lemma part_nonpos {D : ι → LateRow p} (hD : ∀ i, (D i).Legal m) (q : Parts D m) (s : ℝ) : part D q s ≤ 0 := by
  refine mul_nonpos_of_nonneg_of_nonpos (hD q.1.1).1.le ?_
  split_ifs
  · linarith [exp_pos s]
  · have := SemiparametricIntervals.found_pos s; exact log_nonpos this.1.le this.2.le

omit [Fintype ι] in
lemma part_smooth (D : ι → LateRow p) (q : Parts D m) : ContDiff ℝ 2 (part D q) := by
  unfold part
  split_ifs
  · exact contDiff_const.mul contDiff_exp.neg
  · exact contDiff_const.mul ((contDiff_const.sub (contDiff_exp.comp contDiff_exp.neg)).log fun s => (SemiparametricIntervals.found_pos s).1.ne')

/-- Every part is finite everywhere. -/
def FineU (D : ι → LateRow p) : Set (Parts D m → ℝ) := ⋂ q, (LinearMap.proj q : (Parts D m → ℝ) →ₗ[ℝ] ℝ) ⁻¹' Set.univ

omit [Fintype ι] in
lemma fineU (D : ι → LateRow p) (u : Parts D m → ℝ) : u ∈ FineU D := Set.mem_iInter.2 fun _ => trivial

lemma total_strict {D : ι → LateRow p} (hD : ∀ i, (D i).Legal m) : StrictConcaveOn ℝ (FineU D) (total (m := m) D) := by
  exact strict_sum (fun q => (LinearMap.proj q : (Parts D m → ℝ) →ₗ[ℝ] ℝ)) (part_strict hD) fun _ _ h => funext h

lemma total_closed {D : ι → LateRow p} (hD : ∀ i, (D i).Legal m) : ClosedFn (FineU D) (total (m := m) D) := by
  refine closed_sum (F := fun q (u : Parts D m → ℝ) => part D q (u q)) (fun q t => ?_) (fun q => ?_) fun q u _ => part_nonpos hD q _
  · have e : {u : Parts D m → ℝ | u ∈ (LinearMap.proj q : (Parts D m → ℝ) →ₗ[ℝ] ℝ) ⁻¹' Set.univ ∧ t ≤ part D q (u q)} = (fun u : Parts D m → ℝ => part D q (u q)) ⁻¹' Set.Ici t := by ext; simp
    rw [e]; exact isClosed_Ici.preimage ((part_smooth D q).continuous.comp (continuous_apply q))
  · exact ((part_smooth D q).continuous.comp (continuous_apply q)).continuousOn

lemma total_smooth (D : ι → LateRow p) : ContDiffOn ℝ 2 (total (m := m) D) (FineU D) := by
  exact (ContDiff.sum fun q _ => (part_smooth D q).comp (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Parts D m => ℝ) q).contDiff).contDiffOn

/-! ## The likelihood of these parameters -/

/-- No failure age that no unit ran through is before an entry: what (a) is not. -/
def Ok (m : ℕ) (D : ι → LateRow p) : Prop := ∀ j : Fin m, Fails D j → ¬Through D j → ∀ i, ¬(D i).After j

lemma pow_eq (η v : ℝ) : exp (-exp η) ^ exp v = exp (-exp (η + v)) := by rw [← exp_mul, exp_add, neg_mul]

lemma factor_left {D : ι → LateRow p} (x : Par D m) (i : ι) (j : Left D m) :
    (D i).factor x.1 j.1 (base D x.2 j.1) = (if (D i).Ran j.1 then exp (-exp (score D (i, j) x)) else 1) * if (D i).FailsAt j.1 then 1 - exp (-exp (score D (i, j) x)) else 1 := by
  have e : base D x.2 j.1 = exp (-exp (x.2 j)) := by simp only [base, j.2, and_self, dite_true]
  simp only [LateRow.factor, e, pow_eq]; rfl

lemma factor_rest {D : ι → LateRow p} (x : Par D m) (i : ι) {j : Fin m} (h : ¬(Fails D j ∧ Through D j)) : (D i).factor x.1 j (base D x.2 j) = 1 := by
  by_cases hf : Fails D j
  · have nr : ¬(D i).Ran j := fun hr => h ⟨hf, i, hr⟩
    have e : base D x.2 j = 0 := by unfold base; rw [dite_eq_right h]; simp only [hf, ite_true]
    simp only [LateRow.factor, e, nr, ite_false, one_mul, zero_rpow (exp_pos _).ne', sub_zero, ite_self]
  · have nf : ¬(D i).FailsAt j := fun hr => hf ⟨i, hr⟩
    have e : base D x.2 j = 1 := by unfold base; rw [dite_eq_right h]; simp only [hf, ite_false]
    simp only [LateRow.factor, e, nf, ite_false, one_rpow, ite_self, mul_one]

lemma factor_pos {D : ι → LateRow p} (x : Par D m) (i : ι) (j : Fin m) : 0 < (D i).factor x.1 j (base D x.2 j) := by
  by_cases h : Fails D j ∧ Through D j
  · rw [factor_left x i ⟨j, h⟩]
    have := SemiparametricIntervals.found_pos (score D (i, ⟨j, h⟩) x)
    split_ifs <;> simp [exp_pos, this.1]
  · rw [factor_rest x i h]; exact one_pos

lemma base_fine {D : ι → LateRow p} (ok : Ok m D) (x : Par D m) : Fine D x.1 (base D x.2) := by
  refine ⟨fun j => ?_, fun i => by rw [chance_eq]; exact prod_pos fun j _ => factor_pos x i j⟩
  unfold base
  split_ifs with h1 h2
  · exact ⟨(exp_pos _).le, exp_le_one_iff.2 (neg_nonpos.2 (exp_pos _).le), fun h => absurd h (exp_pos _).ne'⟩
  · exact ⟨le_rfl, zero_le_one, fun _ => ok j h2 fun h => h1 ⟨h2, h⟩⟩
  · exact ⟨zero_le_one, le_rfl, fun h => absurd h one_ne_zero⟩

/-- The log-likelihood is the sum of the parts. -/
lemma lik_eq (D : ι → LateRow p) (x : Par D m) : lateLik D x.1 (base D x.2) = total D (scores D x) := by
  classical
  have h1 : ∀ i, (D i).n * log ((D i).chance x.1 (base D x.2)) = ∑ j : Left D m, if (D i).Ran j.1 ∨ (D i).FailsAt j.1 then (D i).n * (if (D i).Ran j.1 then -exp (score D (i, j) x) else log (1 - exp (-exp (score D (i, j) x)))) else 0 := fun i => by
    rw [chance_eq, log_prod fun j _ => (factor_pos x i j).ne', ← Fintype.sum_subtype_add_sum_subtype fun j => Fails D j ∧ Through D j]
    have h0 : ∑ j : {j // ¬(Fails D j ∧ Through D j)}, log ((D i).factor x.1 j.1 (base D x.2 j.1)) = 0 := sum_eq_zero fun j _ => by rw [factor_rest x i j.2, log_one]
    rw [h0, add_zero, mul_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [factor_left x i j]
    by_cases a : (D i).Ran j.1
    · have b : ¬(D i).FailsAt j.1 := fun b => not_both (D i) j.1 ⟨a, b⟩
      simp [a, b]
    · by_cases b : (D i).FailsAt j.1 <;> simp [a, b]
  simp only [lateLik, h1, total]
  rw [← sum_product', univ_product_univ, ← sum_filter]
  exact (sum_subtype_eq_sum_filter (s := univ) (p := fun q : ι × Left D m => (D q.1).Ran q.2.1 ∨ (D q.1).FailsAt q.2.1)
    (fun q => (D q.1).n * if (D q.1).Ran q.2.1 then -exp (score D q x) else log (1 - exp (-exp (score D q x))))).symm.trans (by rw [subtype_univ]; rfl)

/-- Any coefficients and baseline at which no row has the chance 0 are no better than the same coefficients with one of these baselines, which is the same at the ages that remain. -/
lemma to_par {D : ι → LateRow p} (hD : ∀ i, (D i).Legal m) {β : Fin p → ℝ} {a : Fin m → ℝ} (h : Fine D β a) : ∃ x : Par D m, x.1 = β ∧ (∀ j : Left D m, base D x.2 j.1 = a j.1) ∧ lateLik D β a ≤ lateLik D x.1 (base D x.2) := by
  have fpos : ∀ i j, 0 < (D i).factor β j (a j) := fun i j => by
    refine lt_of_le_of_ne (factor_nonneg _ β j (h.1 j).1 (h.1 j).2.1).1 fun h0 => ?_
    have := h.2 i
    rw [chance_eq, prod_eq_zero (mem_univ j) h0.symm] at this; exact lt_irrefl _ this
  have in01 : ∀ j : Left D m, 0 < a j.1 ∧ a j.1 < 1 := fun ⟨j, ⟨i, hi⟩, i', hi'⟩ => by
    constructor
    · refine lt_of_le_of_ne (h.1 j).1 fun h0 => ?_
      have := fpos i' j
      simp only [LateRow.factor, hi', ite_true, ← h0, zero_rpow (exp_pos _).ne', zero_mul, lt_irrefl] at this
    · refine lt_of_le_of_ne (h.1 j).2.1 fun h0 => ?_
      have := fpos i j
      simp only [LateRow.factor, hi, ite_true, h0, one_rpow, sub_self, mul_zero, lt_irrefl] at this
  set x : Par D m := (β, fun j => log (-log (a j.1)))
  have e : ∀ j : Left D m, base D x.2 j.1 = a j.1 := fun j => by
    have h1 := in01 j
    have e : base D x.2 j.1 = exp (-exp (x.2 j)) := by simp only [base, j.2, and_self, dite_true]
    rw [e]; simp only [x]
    rw [exp_log (neg_pos.2 (log_neg h1.1 h1.2)), neg_neg, exp_log h1.1]
  refine ⟨x, rfl, e, sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (log_le_log (h.2 i) ?_) (hD i).1.le⟩
  rw [chance_eq, chance_eq]
  refine prod_le_prod₀ (fun j _ => (fpos i j).le) fun j _ => ?_
  by_cases hj : Fails D j ∧ Through D j
  · rw [e ⟨j, hj⟩]
  · have e2 : (D i).factor β j (base D x.2 j) = 1 := factor_rest x i hj
    rw [e2]; exact (factor_nonneg _ β j (h.1 j).1 (h.1 j).2.1).2

/-- A best answer in these parameters. -/
def BestPar (D : ι → LateRow p) (x : Par D m) : Prop := ∀ y : Par D m, lateLik D y.1 (base D y.2) ≤ lateLik D x.1 (base D x.2)

lemma best_of_par {D : ι → LateRow p} (hD : ∀ i, (D i).Legal m) (ok : Ok m D) {x : Par D m} (h : BestPar D x) : BestLate D x.1 (base D x.2) :=
  ⟨base_fine ok x, fun β' a' h' => by obtain ⟨y, rfl, -, hle⟩ := to_par hD h'; exact hle.trans (h y)⟩

/-- No inequalities. -/
def noIneq (D : ι → LateRow p) : Empty → Par D m →ₗ[ℝ] ℝ := fun e => e.elim

omit [Fintype ι] in
lemma any (D : ι → LateRow p) (x : Par D m) : x ∈ Poly (noIneq D) 0 := fun e => e.elim

lemma bestPar_iff (D : ι → LateRow p) (x : Par D m) : BestPar D x ↔ Best (Poly (noIneq D) 0) (scores D) (FineU D) (total D) x := by
  simp only [BestPar, lik_eq]
  exact ⟨fun h => ⟨any D x, fineU D _, fun y _ _ => h y⟩, fun h y => h.2.2 y (any D y) (fineU D _)⟩

/-! ## Directions -/

/-- `d` agrees with the data: at each age that remains, every failure is at least as high along it as every unit that ran through it. -/
def Agrees (m : ℕ) (D : ι → LateRow p) (d : Fin p → ℝ) : Prop := ∀ j : Left D m, ∀ i i', (D i).FailsAt j.1 → (D i').Ran j.1 → d ⬝ᵥ (D i').z ≤ d ⬝ᵥ (D i).z

/-- One of these comparisons is strict. -/
def Strict (m : ℕ) (D : ι → LateRow p) (d : Fin p → ℝ) : Prop := ∃ j : Left D m, ∃ i i', (D i).FailsAt j.1 ∧ (D i').Ran j.1 ∧ d ⬝ᵥ (D i').z < d ⬝ᵥ (D i).z

/-- `d` is level at every age that remains. -/
def Level (m : ℕ) (D : ι → LateRow p) (d : Fin p → ℝ) : Prop := ∀ j : Left D m, ∀ i i', (D i).FailsAt j.1 → (D i').Ran j.1 → d ⬝ᵥ (D i').z = d ⬝ᵥ (D i).z

omit [Fintype ι] in
lemma score_line (D : ι → LateRow p) (q : ι × Left D m) (x w : Par D m) (s : ℝ) : score D q (x + s • w) = score D q x + score D q w * s := by rw [map_add, map_smul, smul_eq_mul, mul_comm]

/-- A direction that goes against a part takes the log-likelihood to minus infinity. -/
lemma falls_against {D : ι → LateRow p} (hD : ∀ i, (D i).Legal m) (x : Par D m) {w : Par D m} {i : ι} {j : Left D m}
    (h : ((D i).Ran j.1 ∧ 0 < score D (i, j) w) ∨ ((D i).FailsAt j.1 ∧ score D (i, j) w < 0)) : Falls (scores D) (FineU D) (total D) x w := by
  have hq : (D i).Ran j.1 ∨ (D i).FailsAt j.1 := h.imp And.left And.left
  refine falls_of_part (F := fun q (u : Parts D m → ℝ) => part D q (u q)) (fun q u _ => part_nonpos hD q _) ⟨(i, j), hq⟩ fun t => ?_
  have hn := (hD i).1
  have e : ∀ s : ℝ, scores D (x + s • w) ⟨(i, j), hq⟩ = score D (i, j) x + score D (i, j) w * s := fun s => score_line D (i, j) x w s
  rcases h with ⟨hr, hw⟩ | ⟨hf, hw⟩
  · have h1 : Filter.Tendsto (fun s : ℝ => (D i).n * (score D (i, j) x + score D (i, j) w * s)) Filter.atTop Filter.atTop :=
      (Filter.tendsto_atTop_add_const_left _ _ (Filter.tendsto_id.const_mul_atTop hw)).const_mul_atTop hn
    filter_upwards [h1.eventually_gt_atTop (-t)] with s hs _
    rw [e]
    simp only [part, hr, ite_true]
    nlinarith [add_one_le_exp (score D (i, j) x + score D (i, j) w * s)]
  · have nr : ¬(D i).Ran j.1 := fun a => not_both (D i) j.1 ⟨a, hf⟩
    have h1 : Filter.Tendsto (fun s : ℝ => (D i).n * (score D (i, j) x + score D (i, j) w * s)) Filter.atTop Filter.atBot :=
      (Filter.tendsto_atBot_add_const_left _ _ (Filter.tendsto_id.const_mul_atTop_of_neg hw)).const_mul_atBot hn
    filter_upwards [h1.eventually_lt_atBot t] with s hs _
    rw [e]
    simp only [part, nr, ite_false]
    refine lt_of_le_of_lt (mul_le_mul_of_nonneg_left ?_ hn.le) hs
    have h2 := log_le_log (SemiparametricIntervals.found_pos (score D (i, j) x + score D (i, j) w * s)).1 (show _ ≤ exp (score D (i, j) x + score D (i, j) w * s) by linarith [add_one_le_exp (-exp (score D (i, j) x + score D (i, j) w * s))])
    rwa [log_exp] at h2

omit [Fintype ι] in
/-- With numbers `h j` a direction agrees at every part. -/
lemma lift_agrees {D : ι → LateRow p} {d : Fin p → ℝ} (h : Agrees m D d) : ∃ w : Par D m, w.1 = d ∧ ∀ i j, ((D i).Ran j.1 → score D (i, j) w ≤ 0) ∧ ((D i).FailsAt j.1 → 0 ≤ score D (i, j) w) := by
  classical
  -- the least `v` of the failures
  have low : ∀ j : Left D m, ∃ h : ℝ, ∀ i, ((D i).Ran j.1 → h + d ⬝ᵥ (D i).z ≤ 0) ∧ ((D i).FailsAt j.1 → 0 ≤ h + d ⬝ᵥ (D i).z) := fun j => by
    obtain ⟨i₁, h1⟩ := j.2.1
    obtain ⟨i₂, h2⟩ := j.2.2
    have bdd : BddAbove {v | ∃ i, (D i).Ran j.1 ∧ v = d ⬝ᵥ (D i).z} := ⟨d ⬝ᵥ (D i₁).z, by rintro v ⟨i, hi, rfl⟩; exact h j i₁ i h1 hi⟩
    refine ⟨-sSup {v | ∃ i, (D i).Ran j.1 ∧ v = d ⬝ᵥ (D i).z}, fun i => ⟨fun hi => ?_, fun hi => ?_⟩⟩
    · linarith [le_csSup bdd ⟨i, hi, rfl⟩]
    · have : sSup {v | ∃ i, (D i).Ran j.1 ∧ v = d ⬝ᵥ (D i).z} ≤ d ⬝ᵥ (D i).z := csSup_le ⟨_, i₂, h2, rfl⟩ (by rintro v ⟨i', hi', rfl⟩; exact h j i i' hi hi')
      linarith
  choose g hg using low
  exact ⟨(d, g), rfl, fun i j => hg j i⟩

lemma scores_zero_iff (D : ι → LateRow p) (w : Par D m) : scores D w = 0 ↔ ∀ i j, (D i).Ran j.1 ∨ (D i).FailsAt j.1 → score D (i, j) w = 0 :=
  ⟨fun h i j hq => congrFun h ⟨(i, j), hq⟩, fun h => funext fun q => h q.1.1 q.1.2 q.2⟩

lemma open_falls {D : ι → LateRow p} (hD : ∀ i, (D i).Legal m) (hno : ¬∃ d, Agrees m D d ∧ Strict m D d) {w : Par D m} (hw : scores D w ≠ 0) :
    ∃ x ∈ Poly (noIneq D) 0, scores D x ∈ FineU D ∧ Falls (scores D) (FineU D) (total D) x w := by
  refine ⟨0, any D 0, fineU D _, ?_⟩
  by_contra hf
  have r : ∀ i j, (D i).Ran j.1 → score D (i, j) w ≤ 0 := fun i j h => not_lt.1 fun h' => hf (falls_against hD 0 (.inl ⟨h, h'⟩))
  have f : ∀ i j, (D i).FailsAt j.1 → 0 ≤ score D (i, j) w := fun i j h => not_lt.1 fun h' => hf (falls_against hD 0 (.inr ⟨h, h'⟩))
  have sc : ∀ i (j : Left D m), score D (i, j) w = w.2 j + w.1 ⬝ᵥ (D i).z := fun _ _ => rfl
  have ag : Agrees m D w.1 := fun j i i' h1 h2 => by have a := f i j h1; have b := r i' j h2; rw [sc] at a b; linarith
  refine hw ((scores_zero_iff D w).2 fun i j hq => ?_)
  by_contra h0
  obtain ⟨i₁, h1⟩ := j.2.1
  obtain ⟨i₂, h2⟩ := j.2.2
  rcases hq with h | h
  · have a := lt_of_le_of_ne (r i j h) h0; have b := f i₁ j h1
    exact hno ⟨w.1, ag, j, i₁, i, h1, h, by rw [sc] at a b; linarith⟩
  · have a := lt_of_le_of_ne (f i j h) (Ne.symm h0); have b := r i₂ j h2
    exact hno ⟨w.1, ag, j, i, i₂, h, h2, by rw [sc] at a b; linarith⟩

/-! ## Theorem 2 -/

/-- **Theorem 2 (b)** of semiparametric.rst: if (a) does not hold, there is a best answer exactly if no direction agrees with the data at every remaining age with one of the comparisons strict. -/
theorem late_best_iff {D : ι → LateRow p} (hD : ∀ i, (D i).Legal m) (ok : Ok m D) : (∃ β a, BestLate (m := m) D β a) ↔ ¬∃ d, Agrees m D d ∧ Strict m D d := by
  constructor
  · rintro ⟨β, a, hf, best⟩ ⟨d, ag, j, i, i', h1, h2, hlt⟩
    obtain ⟨x, hx, -, hle⟩ := to_par hD hf
    obtain ⟨w, hw, sg⟩ := lift_agrees ag
    have key : ∀ q : Parts D m, part D q (score D q.1 x) ≤ part D q (score D q.1 (x + w)) ∧ (score D q.1 w ≠ 0 → part D q (score D q.1 x) < part D q (score D q.1 (x + w))) := fun ⟨(i, j), hq⟩ => by
      have hn := (hD i).1
      rw [map_add]
      by_cases hr : (D i).Ran j.1
      · have s1 := (sg i j).1 hr
        simp only [part, hr, ite_true]
        exact ⟨mul_le_mul_of_nonneg_left (neg_le_neg (exp_le_exp.2 (by linarith))) hn.le, fun h0 => mul_lt_mul_of_pos_left (neg_lt_neg (exp_lt_exp.2 (by linarith [lt_of_le_of_ne s1 h0]))) hn⟩
      · have s1 := (sg i j).2 (hq.resolve_left hr)
        simp only [part, hr, ite_false]
        have p1 := (SemiparametricIntervals.found_pos (score D (i, j) x)).1
        refine ⟨mul_le_mul_of_nonneg_left (log_le_log p1 ?_) hn.le, fun h0 => mul_lt_mul_of_pos_left (log_lt_log p1 ?_) hn⟩
        · exact sub_le_sub_left (exp_le_exp.2 (neg_le_neg (exp_le_exp.2 (by linarith)))) 1
        · exact sub_lt_sub_left (exp_lt_exp.2 (neg_lt_neg (exp_lt_exp.2 (by linarith [lt_of_le_of_ne s1 (Ne.symm h0)])))) 1
    have some : ∃ q : Parts D m, score D q.1 w ≠ 0 := by
      by_contra hc
      push Not at hc
      have a1 := hc ⟨(i, j), .inr h1⟩; have a2 := hc ⟨(i', j), .inl h2⟩
      have sc : ∀ i (j : Left D m), score D (i, j) w = w.2 j + w.1 ⬝ᵥ (D i).z := fun _ _ => rfl
      rw [sc, hw] at a1 a2; linarith
    obtain ⟨q, hq⟩ := some
    have lt : total D (scores D x) < total D (scores D (x + w)) := sum_lt_sum (fun q _ => (key q).1) ⟨q, mem_univ q, (key q).2 hq⟩
    have := best _ _ (base_fine ok (x + w))
    rw [lik_eq] at this hle
    linarith
  · intro hno
    obtain ⟨x, hx⟩ := lemmaA_exists (total_strict hD).concaveOn (total_closed hD) (A := noIneq D) (b := 0) (M := scores D) ⟨0, any D 0, fineU D _⟩ fun w _ hw => open_falls hD hno hw
    exact ⟨x.1, _, best_of_par hD ok ((bestPar_iff D x).2 hx)⟩

/-- **Theorem 2 (c)** of semiparametric.rst: there is no lower peak. In the coefficients and the logs of the rises, a point such that towards every other one the log-likelihood is not higher at some places as near as one likes is a best answer. -/
theorem late_no_lower_peak {D : ι → LateRow p} (hD : ∀ i, (D i).Legal m) (ok : Ok m D) {x : Par D m}
    (flat : ∀ y : Par D m, ∃ᶠ t in nhdsWithin (0:ℝ) (Set.Ioi 0), lateLik D (x + t • (y - x)).1 (base D (x + t • (y - x)).2) ≤ lateLik D x.1 (base D x.2)) : BestLate D x.1 (base D x.2) := by
  refine best_of_par hD ok fun y => ?_
  by_contra h
  push Not at h
  obtain ⟨t, ht, h1⟩ := ((flat y).and_eventually (Ioo_mem_nhdsGT one_pos)).exists
  have e : (1 - t) • scores D x + t • scores D y = scores D (x + t • (y - x)) := by rw [← map_smul, ← map_smul, ← map_add]; congr 1; module
  have h2 := (total_strict hD).concaveOn.2 (fineU D (scores D x)) (fineU D (scores D y)) (by linarith [h1.2] : 0 ≤ 1 - t) h1.1.le (by ring)
  rw [e] at h2
  simp only [lik_eq, smul_eq_mul] at h2 h ht
  nlinarith [h1.1]

omit [Fintype ι] in
lemma scores_inj {D : ι → LateRow p} (hl : ∀ d, Level m D d → d = 0) {w : Par D m} (h : ∀ i j, (D i).Ran j.1 ∨ (D i).FailsAt j.1 → score D (i, j) w = 0) : w = 0 := by
  have sc : ∀ i (j : Left D m), score D (i, j) w = w.2 j + w.1 ⬝ᵥ (D i).z := fun _ _ => rfl
  have hd : w.1 = 0 := hl _ fun j i i' h1 h2 => by have a := h i j (.inr h1); have b := h i' j (.inl h2); rw [sc] at a b; linarith
  refine Prod.ext hd (funext fun j => ?_)
  obtain ⟨i, hi⟩ := j.2.1
  have := h i j (.inr hi); rw [sc, hd, zero_dotProduct, add_zero] at this; exact this

/-- **After Theorem 2** of semiparametric.rst: where there is a best answer, there is one only, in the coefficients and the logs of the rises, exactly if no direction but 0 is level at every remaining age. -/
theorem late_one_best {D : ι → LateRow p} (hD : ∀ i, (D i).Legal m) {x : Par D m} (hx : BestPar D x) : (∀ y : Par D m, BestPar D y → y = x) ↔ ∀ d, Level m D d → d = 0 := by
  constructor
  · intro one d hd
    obtain ⟨w, hw, sg⟩ := lift_agrees (m := m) (D := D) (d := d) fun j i i' h1 h2 => (hd j i i' h1 h2).le
    have sc : ∀ i (j : Left D m), score D (i, j) w = w.2 j + w.1 ⬝ᵥ (D i).z := fun _ _ => rfl
    have h0 : scores D w = 0 := (scores_zero_iff D w).2 fun i j hq => by
      obtain ⟨i₁, h1⟩ := j.2.1
      obtain ⟨i₂, h2⟩ := j.2.2
      have a := (sg i₁ j).2 h1; have b := (sg i₂ j).1 h2; have c := hd j i₁ i₂ h1 h2
      rw [sc, hw] at a b
      rcases hq with h | h
      · have := hd j i₁ i h1 h; rw [sc, hw]; linarith
      · have := hd j i i₂ h h2; rw [sc, hw]; linarith
    have := one (x + w) fun y => by rw [lik_eq D (x + w), map_add, h0, add_zero, ← lik_eq]; exact hx y
    have hw0 : w = 0 := by simpa using this
    rw [← hw, hw0]; rfl
  · intro hl y hy
    exact lemmaA_one (total_strict hD) (fun w hw => scores_inj hl ((scores_zero_iff D w).1 hw)) ((bestPar_iff D y).1 hy) ((bestPar_iff D x).1 hx)

/-- The parameters as a list of numbers, with the usual distance. -/
abbrev Nums (D : ι → LateRow p) (m : ℕ) := EuclideanSpace ℝ (Fin p ⊕ Left D m)

/-- The coefficients and the logs of the rises of the list. -/
noncomputable def par (D : ι → LateRow p) : Nums D m →ₗ[ℝ] Par D m where
  toFun x := (fun i => x (.inl i), fun k => x (.inr k))
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

/-- **After Theorem 2** of semiparametric.rst: then the climb of Lemma B, in the coefficients and the logs of the rises, tends to the best answer from any start. -/
theorem late_climb {D : ι → LateRow p} (hD : ∀ i, (D i).Legal m) (hno : ¬∃ d, Agrees m D d ∧ Strict m D d) (hl : ∀ d, Level m D d → d = 0) (x₀ : Nums D m) :
    ∃ a, BestPar D (par D a) ∧ ∀ x : ℕ → Nums D m, x 0 = x₀ →
      (∀ k, SemiparametricClimb.Step Set.univ Set.univ (fun x => total D (scores D (par D x))) (slopeAt ((scores D).comp (par D)) (total D)) (x k) (x (k + 1))) → Filter.Tendsto x Filter.atTop (nhds a) := by
  have p0 : ∀ w : Nums D m, par D w = 0 → w = 0 := fun w h => by
    ext j
    cases j with
    | inl i => exact congrFun (congrArg Prod.fst h) i
    | inr k => exact congrFun (congrArg Prod.snd h) k
  have onto : ∀ y : Par D m, ∃ x, par D x = y := fun y => ⟨WithLp.toLp 2 (Sum.elim y.1 y.2), rfl⟩
  have inj : ∀ w : Nums D m, ((scores D).comp (par D)) w = 0 → w = 0 := fun w hw => p0 w (scores_inj hl ((scores_zero_iff D _).1 hw))
  have u1 : Poly (fun k => (noIneq (m := m) D k).comp (par D)) 0 = Set.univ := Set.eq_univ_of_forall fun x e => e.elim
  have u2 : ((scores (m := m) D).comp (par D)) ⁻¹' (FineU D) = Set.univ := Set.eq_univ_of_forall fun x => fineU D _
  have op : IsOpen (FineU (m := m) D) := by rw [show FineU (m := m) D = Set.univ from Set.eq_univ_of_forall (fineU D)]; exact isOpen_univ
  obtain ⟨a, h1, h2, -⟩ := climb_arrives (A := fun k => (noIneq D k).comp (par D)) (b := 0) (M := (scores D).comp (par D)) (total_strict hD) (total_closed hD) op (total_smooth D) inj (fun w hw0 _ => by
      obtain ⟨x, -, a2, a3⟩ := open_falls hD hno (w := par D w) fun h => hw0 (inj w h)
      obtain ⟨y, rfl⟩ := onto x
      exact ⟨y, fun e => e.elim, a2, a3⟩) (x₀ := x₀) (fun e => e.elim) (fineU D _)
  rw [u1, u2] at h2
  refine ⟨a, (bestPar_iff D _).2 ⟨any D _, fineU D _, fun y _ _ => ?_⟩, h2⟩
  obtain ⟨y, rfl⟩ := onto y
  exact h1.2.2 y (fun e => e.elim) (fineU D _)

#print axioms late_only_at_failures
#print axioms late_none
#print axioms late_best_iff
#print axioms late_no_lower_peak
#print axioms late_one_best
#print axioms late_climb

end Surpyval.SemiparametricLateEntry
