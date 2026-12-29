import SurpyvalProofs.SemiparametricMeans

/-!
# Proportional hazards, the general concave case: the model

For **Theorem 3** of `docs/proofs/semiparametric.rst` (`SemiparametricCausesConcave.lean`): any number of causes, intervals and late entry, no right truncation, over baselines that rise in given steps, with the causes in fixed proportion inside a step.

The parameters of cause `c` are the coefficients `β c` and, for each step `j` in which it may strike, the hazard `y c j` that it gathered from the start of the step's run to the end of the step; the page's `θ` is `log y`, and `y = 0` is its `θ = -∞`. The rise in step `j` is `y c j` less what the run had gathered before (`rise`). In a step with an infinite hazard (`inf`) the causes have shares of it, in proportion to `y c j * exp (β c ⬝ z)`.

* `gath_eq`: "From its entry on a unit met whole runs, and the first steps of one that it left early": what a cause gathers from a cut to any step is a sum of numbers `y c j`; `gathered`: from the start of a run to a step it is `y c j`;
* `alive_mid`, `one_run`, `one_step`: at the point between two others the chances are at least the geometric means of the chances at those, for running units and failures of the kinds (i) to (iii).
-/

open Real Finset
open scoped Matrix Classical

namespace Surpyval.SemiparametricCauses

open SemiparametricMeans

variable {p m C : ℕ}

/-! ## The steps, the data and the likelihood -/

/-- The steps of the fit: the causes that may strike in each, where a new run of each cause starts, and the steps with an infinite hazard. -/
structure Steps (m C : ℕ) where
  may : Fin C → Fin m → Prop
  cut : Fin C → ℕ → Prop
  inf : Fin m → Prop

/-- The coefficients of each cause, and the hazard gathered in the run by the end of each step. -/
abbrev Par (p m C : ℕ) := (Fin C → Fin p → ℝ) × (Fin C → Fin m → ℝ)

variable (K : Steps m C)

/-- The last step before `k`, of the run that step `k - 1` is in, in which cause `c` may strike. -/
noncomputable def Steps.cur (c : Fin C) : ℕ → Option (Fin m)
  | 0 => none
  | k + 1 => if h : ∃ hk : k < m, K.may c ⟨k, hk⟩ then some ⟨k, h.1⟩ else if K.cut c k then none else Steps.cur c k

/-- The step before `k` in the run of step `k`, if there is one. -/
noncomputable def Steps.bef (c : Fin C) (k : ℕ) : Option (Fin m) := if K.cut c k then none else K.cur c k

/-- What was gathered by the end of a step: nothing without one. -/
def val (y : Fin m → ℝ) : Option (Fin m) → ℝ
  | none => 0
  | some j => y j

/-- The rise of cause `c` in step `j`. -/
noncomputable def rise (y : Fin C → Fin m → ℝ) (c : Fin C) (j : Fin m) : ℝ := y c j - val (y c) (K.bef c j)

/-- The hazard of cause `c` in step `j` for a unit with the covariates `z`; in a step with an infinite hazard, its weight in the shares. -/
noncomputable def haz (x : Par p m C) (z : Fin p → ℝ) (c : Fin C) (j : Fin m) : ℝ :=
  if K.may c j then (if K.inf j then x.2 c j else rise K x.2 c j) * exp (x.1 c ⬝ᵥ z) else 0

/-- That of all causes. -/
noncomputable def lam (x : Par p m C) (z : Fin p → ℝ) (j : Fin m) : ℝ := ∑ c, haz K x z c j

/-- The chance to live past step `j`. -/
noncomputable def past (x : Par p m C) (z : Fin p → ℝ) (j : Fin m) : ℝ := if K.inf j then 0 else exp (-lam K x z j)

/-- The chance to fail in step `j` of cause `c`, once it is reached: the causes share the failures as their hazards. -/
noncomputable def fail (x : Par p m C) (z : Fin p → ℝ) (j : Fin m) (c : Fin C) : ℝ := haz K x z c j / lam K x z j * (1 - past K x z j)

/-- What is known of a unit: it was still running before step `stop`, or it failed in one of the steps from `a` to `b`, of one of the causes in `Q`. -/
inductive Known (m C : ℕ) where
  | running (stop : ℕ)
  | failed (a b : Fin m) (Q : Finset (Fin C))

/-- `n` units with the covariates `z` that entered before step `start`. -/
structure CauseRow (p m C : ℕ) where
  start : ℕ
  known : Known m C
  z : Fin p → ℝ
  n : ℝ

/-- The chance to live past the steps from the entry to before `k`. -/
noncomputable def CauseRow.upTo (r : CauseRow p m C) (x : Par p m C) (k : ℕ) : ℝ := ∏ j ∈ univ.filter fun j : Fin m => r.start ≤ (j : ℕ) ∧ (j : ℕ) < k, past K x r.z j

/-- The chance of what is known, given the entry. -/
noncomputable def CauseRow.chance (r : CauseRow p m C) (x : Par p m C) : ℝ :=
  match r.known with
  | .running stop => r.upTo K x stop
  | .failed a b Q => ∑ j ∈ univ.filter fun j : Fin m => (a : ℕ) ≤ j ∧ (j : ℕ) < b + 1, ∑ c ∈ Q, r.upTo K x j * fail K x r.z j c

/-- The parameters: no rise is below 0, and the shares of an infinite hazard are not all 0. -/
def Allowed (x : Par p m C) : Prop := (∀ c j, 0 ≤ x.2 c j) ∧ (∀ c j, K.may c j → ¬K.inf j → 0 ≤ rise K x.2 c j) ∧ ∀ j, K.inf j → ∃ c, K.may c j ∧ 0 < x.2 c j

/-! ## What a cause gathers from a cut on -/

variable {K}

/-- As `Steps.cur`, for the steps from `r` on. -/
noncomputable def curFrom (K : Steps m C) (c : Fin C) (r : ℕ) : ℕ → Option (Fin m)
  | 0 => none
  | n + 1 => if h : ∃ hk : r + n < m, K.may c ⟨r + n, hk⟩ then some ⟨r + n, h.1⟩ else if K.cut c (r + n) then none else curFrom K c r n

/-- What the whole runs before the last one gathered. -/
noncomputable def whole (K : Steps m C) (c : Fin C) (r : ℕ) (y : Fin m → ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => whole K c r y n + if K.cut c (r + n) then val y (curFrom K c r n) else 0

/-- What cause `c` gathers from step `r` to before step `k`. -/
noncomputable def gath (K : Steps m C) (y : Fin C → Fin m → ℝ) (c : Fin C) (r k : ℕ) : ℝ := ∑ j ∈ univ.filter fun j : Fin m => r ≤ (j : ℕ) ∧ (j : ℕ) < k, if K.may c j then rise K y c j else 0

/-- Steps from `r` to before `k + 1`. -/
lemma steps_succ {r k : ℕ} (h : r ≤ k) (hk : k < m) : (univ.filter fun j : Fin m => r ≤ (j : ℕ) ∧ (j : ℕ) < k + 1) = insert ⟨k, hk⟩ (univ.filter fun j : Fin m => r ≤ (j : ℕ) ∧ (j : ℕ) < k) := by
  ext i; simp only [mem_filter, mem_univ, true_and, mem_insert, Fin.ext_iff]; omega

lemma steps_end {r k : ℕ} (hk : ¬k < m) : (univ.filter fun j : Fin m => r ≤ (j : ℕ) ∧ (j : ℕ) < k + 1) = univ.filter fun j : Fin m => r ≤ (j : ℕ) ∧ (j : ℕ) < k := by
  ext i; simp only [mem_filter, mem_univ, true_and]; have := i.2; omega

lemma cur_from {c : Fin C} {r : ℕ} (hr : r = 0 ∨ K.cut c r) (n : ℕ) : K.bef c (r + n) = if K.cut c (r + n) then none else curFrom K c r n := by
  have key : ∀ n, K.cur c (r + (n + 1)) = curFrom K c r (n + 1) := fun n => by
    induction n with
    | zero =>
      change (if h : ∃ hk : r + 0 < m, K.may c ⟨r + 0, hk⟩ then some ⟨r + 0, h.1⟩ else if K.cut c (r + 0) then none else K.cur c (r + 0)) = if h : ∃ hk : r + 0 < m, K.may c ⟨r + 0, hk⟩ then some ⟨r + 0, h.1⟩ else if K.cut c (r + 0) then none else none
      rcases hr with h | h
      · subst h; rfl
      · have h' : K.cut c (r + 0) := h
        simp only [ite_eq_left h']
    | succ n ih =>
      change (if h : ∃ hk : r + (n + 1) < m, K.may c ⟨r + (n + 1), hk⟩ then some ⟨r + (n + 1), h.1⟩ else if K.cut c (r + (n + 1)) then none else K.cur c (r + (n + 1))) = _
      rw [ih]; rfl
  unfold Steps.bef
  rcases n with _ | n
  · rcases hr with h | h
    · subst h; rfl
    · have h' : K.cut c (r + 0) := h
      rw [ite_eq_left h', ite_eq_left h']
  · rw [key]

/-- *From its entry on a unit met whole runs, and the first steps of one that it left early.* -/
theorem gath_eq (y : Fin C → Fin m → ℝ) {c : Fin C} {r : ℕ} (hr : r = 0 ∨ K.cut c r) (n : ℕ) : gath K y c r (r + n) = whole K c r (y c) n + val (y c) (curFrom K c r n) := by
  induction n with
  | zero => simp only [gath, whole, curFrom, val, add_zero]; exact sum_eq_zero fun j hj => by simp only [mem_filter, mem_univ, true_and] at hj; omega
  | succ n ih =>
    have hb := cur_from hr n
    have e : val (y c) (K.bef c (r + n)) + (if K.cut c (r + n) then val (y c) (curFrom K c r n) else 0) = val (y c) (curFrom K c r n) := by
      rw [hb]; split_ifs <;> simp [val]
    by_cases hk : r + n < m
    · have h1 : gath K y c r (r + (n + 1)) = gath K y c r (r + n) + if K.may c ⟨r + n, hk⟩ then rise K y c ⟨r + n, hk⟩ else 0 := by
        unfold gath
        rw [show r + (n + 1) = r + n + 1 by ring, steps_succ (by omega) hk, sum_insert (by simp), add_comm]
      rw [h1, ih]
      by_cases hm : K.may c ⟨r + n, hk⟩
      · have e2 : curFrom K c r (n + 1) = some ⟨r + n, hk⟩ := by simp only [curFrom]; rw [dite_eq_left ⟨hk, hm⟩]
        rw [e2, ite_eq_left hm]; simp only [whole, rise, val] at e ⊢; linarith
      · have e2 : curFrom K c r (n + 1) = if K.cut c (r + n) then none else curFrom K c r n := by simp only [curFrom]; rw [dite_eq_right (fun h => hm h.2)]
        rw [e2, ite_eq_right hm]; simp only [whole]; split_ifs <;> simp [val]
    · have h1 : gath K y c r (r + (n + 1)) = gath K y c r (r + n) := by unfold gath; rw [show r + (n + 1) = r + n + 1 by ring, steps_end hk]
      have e2 : curFrom K c r (n + 1) = if K.cut c (r + n) then none else curFrom K c r n := by simp only [curFrom]; rw [dite_eq_right (fun h => hk h.1)]
      rw [h1, ih, e2]; simp only [whole]; split_ifs <;> simp [val]

/-- With no cut after step `a` the whole runs stay what they were. -/
lemma whole_same (y : Fin m → ℝ) {c : Fin C} {r n s : ℕ} (h : ∀ l, r + n < l → l ≤ r + n + s → ¬K.cut c l) : whole K c r y (n + 1 + s) = whole K c r y (n + 1) := by
  induction s with
  | zero => rfl
  | succ s ih =>
    have := h (r + (n + 1 + s)) (by omega) (by omega)
    change whole K c r y (n + 1 + s) + (if K.cut c (r + (n + 1 + s)) then _ else 0) = _
    rw [ite_eq_right this, add_zero]; exact ih fun l h1 h2 => h l h1 (by omega)

/-- `y c j` is what cause `c` gathered from the start `f` of the run to the end of step `j`. -/
theorem gathered (y : Fin C → Fin m → ℝ) {c : Fin C} {f : ℕ} {j : Fin m} (hf : f = 0 ∨ K.cut c f) (hj : f ≤ j) (hm : K.may c j) (h : ∀ l, f < l → l ≤ j → ¬K.cut c l) : gath K y c f (j + 1) = y c j := by
  obtain ⟨s, hs⟩ := Nat.exists_eq_add_of_le hj
  have h1 := gath_eq y hf (s + 1)
  have h2 := whole_same (K := K) (y c) (c := c) (r := f) (n := 0) (s := s) fun l h1 h2 => h l (by omega) (by omega)
  have h3 : whole K c f (y c) (0 + 1) = 0 := by simp [whole, curFrom, val]
  have h4 : curFrom K c f (s + 1) = some j := by
    simp only [curFrom]
    have e : (⟨f + s, hs ▸ j.2⟩ : Fin m) = j := Fin.ext hs.symm
    rw [dite_eq_left ⟨hs ▸ j.2, by rw [e]; exact hm⟩, e]
  rw [show (j : ℕ) + 1 = f + (s + 1) by omega, h1, h4, show s + 1 = 0 + 1 + s by omega, h2, h3, zero_add]; rfl

/-! ## The point between two others -/

variable {t : ℝ} {x v : Par p m C}

/-- The point between `x` and `v`: the coefficients are the weighted means, and so are the logs `θ` of the gathered hazards. -/
noncomputable def mid (t : ℝ) (x v : Par p m C) : Par p m C := (fun c k => (1 - t) * x.1 c k + t * v.1 c k, fun c j => gm t (x.2 c j) (v.2 c j))

lemma exp_mid (z : Fin p → ℝ) (c : Fin C) : exp ((mid t x v).1 c ⬝ᵥ z) = gm t (exp (x.1 c ⬝ᵥ z)) (exp (v.1 c ⬝ᵥ z)) := by
  rw [gm_exp]; congr 1
  simp only [mid, dotProduct, mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun k _ => by ring

lemma val_nonneg {y : Fin m → ℝ} (h : ∀ j, 0 ≤ y j) (o : Option (Fin m)) : 0 ≤ val y o := by rcases o with _ | j <;> simp [val, h]

lemma val_mid (h1 : t < 1) (c : Fin C) (o : Option (Fin m)) : val ((mid t x v).2 c) o = gm t (val (x.2 c) o) (val (v.2 c) o) := by
  rcases o with _ | j
  · simp only [val]; rw [gm_zero_left h1]
  · rfl

/-- What was gathered in a run, times the hazard ratio, is the geometric mean. -/
lemma part_mid (h1 : t < 1) (hx : Allowed K x) (hv : Allowed K v) (z : Fin p → ℝ) (c : Fin C) (o : Option (Fin m)) :
    exp ((mid t x v).1 c ⬝ᵥ z) * val ((mid t x v).2 c) o = gm t (exp (x.1 c ⬝ᵥ z) * val (x.2 c) o) (exp (v.1 c ⬝ᵥ z) * val (v.2 c) o) := by
  rw [gm_mul (exp_pos _).le (exp_pos _).le (val_nonneg (hx.1 c) o) (val_nonneg (hv.1 c) o), exp_mid, val_mid h1]

lemma part_le (h0 : 0 < t) (h1 : t < 1) (hx : Allowed K x) (hv : Allowed K v) (z : Fin p → ℝ) (c : Fin C) (o : Option (Fin m)) :
    exp ((mid t x v).1 c ⬝ᵥ z) * val ((mid t x v).2 c) o ≤ (1 - t) * (exp (x.1 c ⬝ᵥ z) * val (x.2 c) o) + t * (exp (v.1 c ⬝ᵥ z) * val (v.2 c) o) := by
  rw [part_mid h1 hx hv]
  exact gm_le h0.le h1.le (mul_nonneg (exp_pos _).le (val_nonneg (hx.1 c) o)) (mul_nonneg (exp_pos _).le (val_nonneg (hv.1 c) o))

lemma whole_le (h0 : 0 < t) (h1 : t < 1) (hx : Allowed K x) (hv : Allowed K v) (z : Fin p → ℝ) (c : Fin C) (r n : ℕ) :
    exp ((mid t x v).1 c ⬝ᵥ z) * whole K c r ((mid t x v).2 c) n ≤ (1 - t) * (exp (x.1 c ⬝ᵥ z) * whole K c r (x.2 c) n) + t * (exp (v.1 c ⬝ᵥ z) * whole K c r (v.2 c) n) := by
  induction n with
  | zero => simp [whole]
  | succ n ih =>
    simp only [whole, mul_add]
    have h2 := part_le h0 h1 hx hv z c (curFrom K c r n)
    split_ifs
    · linarith
    · simp only [mul_zero, add_zero]; exact ih

/-- The hazards that a unit runs through are at most the mean. -/
lemma gath_le (h0 : 0 < t) (h1 : t < 1) (hx : Allowed K x) (hv : Allowed K v) (z : Fin p → ℝ) {c : Fin C} {r : ℕ} (hr : r = 0 ∨ K.cut c r) (n : ℕ) :
    exp ((mid t x v).1 c ⬝ᵥ z) * gath K (mid t x v).2 c r (r + n) ≤ (1 - t) * (exp (x.1 c ⬝ᵥ z) * gath K x.2 c r (r + n)) + t * (exp (v.1 c ⬝ᵥ z) * gath K v.2 c r (r + n)) := by
  rw [gath_eq _ hr, gath_eq _ hr, gath_eq _ hr, mul_add, mul_add, mul_add]
  linarith [whole_le h0 h1 hx hv z c r n, part_le h0 h1 hx hv z c (curFrom K c r n)]

/-! ## Units that run through steps -/

/-- All hazards from the entry to before step `k`. -/
noncomputable def CauseRow.load (K : Steps m C) (r : CauseRow p m C) (x : Par p m C) (k : ℕ) : ℝ := ∑ c, exp (x.1 c ⬝ᵥ r.z) * gath K x.2 c r.start k

lemma upTo_eq (r : CauseRow p m C) (x : Par p m C) {k : ℕ} (h : ∀ j : Fin m, r.start ≤ j → (j : ℕ) < k → ¬K.inf j) : r.upTo K x k = exp (-r.load K x k) := by
  have e : ∀ j ∈ univ.filter fun j : Fin m => r.start ≤ (j : ℕ) ∧ (j : ℕ) < k, past K x r.z j = exp (-∑ c, exp (x.1 c ⬝ᵥ r.z) * if K.may c j then rise K x.2 c j else 0) := fun j hj => by
    simp only [mem_filter, mem_univ, true_and] at hj
    have hi := h j hj.1 hj.2
    rw [past, ite_eq_right hi, lam]; congr 2
    refine sum_congr rfl fun c _ => ?_
    simp only [haz, ite_eq_right hi]; split_ifs <;> ring
  unfold CauseRow.upTo CauseRow.load
  rw [prod_congr rfl e, ← exp_sum, sum_neg_distrib, sum_comm]
  congr 2
  exact sum_congr rfl fun c _ => by rw [gath, mul_sum]

lemma upTo_zero (r : CauseRow p m C) (x : Par p m C) {k : ℕ} (h : ∃ j : Fin m, (r.start ≤ (j : ℕ) ∧ (j : ℕ) < k) ∧ K.inf j) : r.upTo K x k = 0 := by
  obtain ⟨j, hj, hi⟩ := h
  exact prod_eq_zero (mem_filter.2 ⟨mem_univ j, hj⟩) (by rw [past, ite_eq_left hi])

lemma load_le (h0 : 0 < t) (h1 : t < 1) (hx : Allowed K x) (hv : Allowed K v) {r : CauseRow p m C} (hr : r.start = 0 ∨ ∀ c, K.cut c r.start) {k : ℕ} (hk : r.start ≤ k) :
    r.load K (mid t x v) k ≤ (1 - t) * r.load K x k + t * r.load K v k := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le hk
  unfold CauseRow.load
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  exact sum_le_sum fun c _ => gath_le h0 h1 hx hv r.z (hr.imp_right fun h => h c) n

/-- *Its chance to run through them is the product of* `exp (-exp s)` *over these*: it is at least the geometric mean. -/
theorem alive_mid (h0 : 0 < t) (h1 : t < 1) (hx : Allowed K x) (hv : Allowed K v) {r : CauseRow p m C} (hr : r.start = 0 ∨ ∀ c, K.cut c r.start) {k : ℕ} (hk : r.start ≤ k) :
    gm t (r.upTo K x k) (r.upTo K v k) ≤ r.upTo K (mid t x v) k := by
  by_cases h : ∃ j : Fin m, (r.start ≤ (j : ℕ) ∧ (j : ℕ) < k) ∧ K.inf j
  · rw [upTo_zero r x h, upTo_zero r v h, upTo_zero r (mid t x v) h, gm_zero_left h1]
  · push Not at h
    have h' : ∀ j : Fin m, r.start ≤ j → (j : ℕ) < k → ¬K.inf j := fun j a b => h j ⟨a, b⟩
    rw [upTo_eq r _ h', upTo_eq r _ h', upTo_eq r _ h']
    exact alive_between (load_le h0 h1 hx hv hr hk)

/-! ## Failures -/

lemma haz_nonneg (hx : Allowed K x) (z : Fin p → ℝ) (c : Fin C) (j : Fin m) : 0 ≤ haz K x z c j := by
  unfold haz; split_ifs with h1 h2
  · exact mul_nonneg (hx.1 c j) (exp_pos _).le
  · exact mul_nonneg (hx.2.1 c j h1 h2) (exp_pos _).le
  · exact le_rfl

lemma haz_le (hx : Allowed K x) (z : Fin p → ℝ) (c : Fin C) (j : Fin m) : haz K x z c j ≤ lam K x z j := single_le_sum (f := fun c => haz K x z c j) (fun c _ => haz_nonneg hx z c j) (mem_univ c)

lemma past_mem (hx : Allowed K x) (z : Fin p → ℝ) (j : Fin m) : 0 ≤ past K x z j ∧ past K x z j ≤ 1 := by
  unfold past; split_ifs
  · exact ⟨le_rfl, zero_le_one⟩
  · exact ⟨(exp_pos _).le, exp_le_one_iff.2 (neg_nonpos.2 (sum_nonneg fun c _ => haz_nonneg hx z c j))⟩

lemma upTo_nonneg (hx : Allowed K x) (r : CauseRow p m C) (k : ℕ) : 0 ≤ r.upTo K x k := prod_nonneg fun j _ => (past_mem hx r.z j).1

lemma fail_nonneg (hx : Allowed K x) (z : Fin p → ℝ) (j : Fin m) (c : Fin C) : 0 ≤ fail K x z j c :=
  mul_nonneg (div_nonneg (haz_nonneg hx z c j) ((haz_nonneg hx z c j).trans (haz_le hx z c j))) (by linarith [(past_mem hx z j).2])

lemma chance_nonneg (hx : Allowed K x) (r : CauseRow p m C) : 0 ≤ r.chance K x := by
  unfold CauseRow.chance
  rcases r.known with stop | ⟨a, b, Q⟩
  · exact upTo_nonneg hx r stop
  · exact sum_nonneg fun j _ => sum_nonneg fun c _ => mul_nonneg (upTo_nonneg hx r _) (fail_nonneg hx _ _ _)

lemma upTo_succ (r : CauseRow p m C) (x : Par p m C) (j : Fin m) (h : r.start ≤ j) : r.upTo K x (j + 1) = r.upTo K x j * past K x r.z j := by
  unfold CauseRow.upTo; rw [steps_succ h j.2, prod_insert (by simp), mul_comm]

/-- **Kind (i)**: a failure of a known cause, or of the only cause there can be, in steps of one run in which no other cause may strike. Its chance is that of living to the first of its steps less that of living past the last. -/
lemma only_cause (hx : Allowed K x) {r : CauseRow p m C} {a b : Fin m} {Q : Finset (Fin C)} (hk : r.known = .failed a b Q) (ha : r.start ≤ a) (hab : a ≤ b) {c : Fin C} (hc : c ∈ Q)
    (ho : ∀ c', c' ≠ c → ∀ j, a ≤ j → j ≤ b → ¬K.may c' j) : r.chance K x = r.upTo K x a - r.upTo K x (b + 1) := by
  have one : ∀ j : Fin m, a ≤ j → j ≤ b → ∑ c' ∈ Q, r.upTo K x j * fail K x r.z j c' = r.upTo K x j - r.upTo K x (j + 1) := fun j h1 h2 => by
    have z0 : ∀ c', c' ≠ c → haz K x r.z c' j = 0 := fun c' h => by unfold haz; rw [ite_eq_right (ho c' h j h1 h2)]
    have e1 : lam K x r.z j = haz K x r.z c j := by unfold lam; exact sum_eq_single c (fun c' _ h => z0 c' h) fun h => absurd (mem_univ c) h
    rw [sum_eq_single c (fun c' _ h => by rw [fail, z0 c' h]; simp) (fun h => absurd hc h), upTo_succ r x j (ha.trans h1)]
    have e2 : fail K x r.z j c = 1 - past K x r.z j := by
      unfold fail; rw [e1]
      by_cases hz : haz K x r.z c j = 0
      · have hi : ¬K.inf j := fun hi => by
          obtain ⟨c', hm, hp⟩ := hx.2.2 j hi
          have : c' = c := by by_contra h; exact ho c' h j h1 h2 hm
          subst this
          unfold haz at hz; rw [ite_eq_left hm, ite_eq_left hi] at hz
          exact (mul_pos hp (exp_pos _)).ne' hz
        rw [past, ite_eq_right hi, e1, hz]; simp
      · rw [div_self hz, one_mul]
    rw [e2]; ring
  unfold CauseRow.chance; rw [hk]
  simp only
  obtain ⟨s, hs⟩ := Nat.exists_eq_add_of_le (show (a : ℕ) ≤ b from hab)
  have key : ∀ n ≤ s + 1, ∑ j ∈ univ.filter fun j : Fin m => (a : ℕ) ≤ j ∧ (j : ℕ) < a + n, ∑ c' ∈ Q, r.upTo K x j * fail K x r.z j c' = r.upTo K x a - r.upTo K x (a + n) := fun n => by
    induction n with
    | zero => intro _; rw [add_zero, sub_self]; exact sum_eq_zero fun j hj => by simp only [mem_filter, mem_univ, true_and] at hj; omega
    | succ n ih =>
      intro hn
      have hb := b.2
      have hk2 : (a : ℕ) + n < m := by omega
      rw [← add_assoc, steps_succ (by omega) hk2, sum_insert (by simp), ih (by omega), one ⟨a + n, hk2⟩ (Fin.le_def.2 (by simp)) (Fin.le_def.2 (by simp only; omega))]
      ring
  have := key (s + 1) le_rfl
  rw [show (b : ℕ) + 1 = a + (s + 1) by omega]; exact this

/-- **Kind (i)**: the chance at the point between is at least the geometric mean. -/
theorem one_run (h0 : 0 < t) (h1 : t < 1) (hx : Allowed K x) (hv : Allowed K v) (hz : Allowed K (mid t x v)) {r : CauseRow p m C} (hr : r.start = 0 ∨ ∀ c, K.cut c r.start) {a b : Fin m} {Q : Finset (Fin C)}
    (hk : r.known = .failed a b Q) (ha : r.start ≤ a) (hab : a ≤ b) {c : Fin C} (hc : c ∈ Q) (ho : ∀ c', c' ≠ c → ∀ j, a ≤ j → j ≤ b → ¬K.may c' j) (hrun : ∀ l, (a : ℕ) < l → l ≤ b → ¬K.cut c l) :
    gm t (r.chance K x) (r.chance K v) ≤ r.chance K (mid t x v) := by
  rw [only_cause hx hk ha hab hc ho, only_cause hv hk ha hab hc ho, only_cause hz hk ha hab hc ho]
  by_cases h : ∃ j : Fin m, (r.start ≤ (j : ℕ) ∧ (j : ℕ) < b + 1) ∧ K.inf j
  · rw [upTo_zero r x h, upTo_zero r v h, upTo_zero r _ h, sub_zero, sub_zero, sub_zero]; exact alive_mid h0 h1 hx hv hr ha
  push Not at h
  have h2 : ∀ j : Fin m, r.start ≤ j → (j : ℕ) < b + 1 → ¬K.inf j := fun j a b => h j ⟨a, b⟩
  have h3 : ∀ j : Fin m, r.start ≤ j → (j : ℕ) < a → ¬K.inf j := fun j i k => h2 j i (by have := Fin.le_def.1 hab; omega)
  obtain ⟨n, hn⟩ := Nat.exists_eq_add_of_le ha
  obtain ⟨s, hs⟩ := Nat.exists_eq_add_of_le (show (a : ℕ) ≤ b from hab)
  have hrc : ∀ c, r.start = 0 ∨ K.cut c r.start := fun c => hr.imp_right fun h => h c
  -- the hazards outside the run, and those gathered in it before and after the interval
  set R : Par p m C → ℝ := fun x => exp (x.1 c ⬝ᵥ r.z) * whole K c r.start (x.2 c) (n + 1) + ∑ c' ∈ univ.erase c, exp (x.1 c' ⬝ᵥ r.z) * gath K x.2 c' r.start a
  set o1 := K.bef c a
  set o2 := curFrom K c r.start (n + (s + 1))
  have L1 : ∀ x : Par p m C, r.load K x a = R x + exp (x.1 c ⬝ᵥ r.z) * val (x.2 c) o1 := fun x => by
    unfold CauseRow.load
    rw [← add_sum_erase _ _ (mem_univ c)]
    have e : gath K x.2 c r.start a = whole K c r.start (x.2 c) (n + 1) + val (x.2 c) o1 := by
      have g1 := gath_eq x.2 (hrc c) n
      have g2 := cur_from (hrc c) n
      rw [← hn] at g1 g2
      simp only [o1]; rw [g1, g2]; simp only [whole, ← hn]; split_ifs <;> simp [val]
    simp only [R]; rw [e]; ring
  have L2 : ∀ x : Par p m C, r.load K x (b + 1) = R x + exp (x.1 c ⬝ᵥ r.z) * val (x.2 c) o2 := fun x => by
    unfold CauseRow.load
    rw [← add_sum_erase _ _ (mem_univ c)]
    have e : gath K x.2 c r.start (b + 1) = whole K c r.start (x.2 c) (n + 1) + val (x.2 c) o2 := by
      rw [show (b : ℕ) + 1 = r.start + (n + (s + 1)) by omega, gath_eq x.2 (hrc c), show n + (s + 1) = n + 1 + s by ring, whole_same]
      · simp only [o2]; rw [show n + (s + 1) = n + 1 + s by ring]
      · intro l l1 l2; exact hrun l (by omega) (by omega)
    have e2 : ∀ c' ∈ univ.erase c, exp (x.1 c' ⬝ᵥ r.z) * gath K x.2 c' r.start (b + 1) = exp (x.1 c' ⬝ᵥ r.z) * gath K x.2 c' r.start a := fun c' hc' => by
      congr 1; unfold gath; symm
      refine sum_subset (fun j hj => ?_) fun j hj hj' => ite_eq_right (ho c' (ne_of_mem_erase hc') j ?_ ?_)
      · simp only [mem_filter, mem_univ, true_and] at hj ⊢; omega
      · simp only [mem_filter, mem_univ, true_and] at hj hj'; exact Fin.le_def.2 (by omega)
      · simp only [mem_filter, mem_univ, true_and] at hj; exact Fin.le_def.2 (by omega)
    simp only [R]; rw [e, sum_congr rfl e2]; ring
  have E : ∀ x : Par p m C, r.upTo K x a - r.upTo K x (b + 1) = exp (-R x) * (exp (-(exp (x.1 c ⬝ᵥ r.z) * val (x.2 c) o1)) - exp (-(exp (x.1 c ⬝ᵥ r.z) * val (x.2 c) o2))) := fun x => by
    rw [upTo_eq r x h2, upTo_eq r x h3, L1, L2, mul_sub, ← exp_add, ← exp_add, ← neg_add, ← neg_add]
  have order : ∀ x : Par p m C, Allowed K x → exp (x.1 c ⬝ᵥ r.z) * val (x.2 c) o1 ≤ exp (x.1 c ⬝ᵥ r.z) * val (x.2 c) o2 := fun x hx => by
    have : r.load K x a ≤ r.load K x (b + 1) := by
      refine sum_le_sum fun c' _ => mul_le_mul_of_nonneg_left (sum_le_sum_of_subset_of_nonneg (fun j hj => ?_) fun j hj _ => ?_) (exp_pos _).le
      · simp only [mem_filter, mem_univ, true_and] at hj ⊢; omega
      · simp only [mem_filter, mem_univ, true_and] at hj
        split_ifs with hm
        · exact hx.2.1 c' j hm (h2 j hj.1 hj.2)
        · exact le_rfl
    rw [L1, L2] at this; linarith
  have nn : ∀ x : Par p m C, Allowed K x → ∀ o, 0 ≤ exp (x.1 c ⬝ᵥ r.z) * val (x.2 c) o := fun x hx o => mul_nonneg (exp_pos _).le (val_nonneg (hx.1 c) o)
  have Rle : R (mid t x v) ≤ (1 - t) * R x + t * R v := by
    have k1 := whole_le h0 h1 hx hv r.z c r.start (n + 1)
    have k2 : ∑ c' ∈ univ.erase c, exp ((mid t x v).1 c' ⬝ᵥ r.z) * gath K (mid t x v).2 c' r.start a ≤ ∑ c' ∈ univ.erase c, ((1 - t) * (exp (x.1 c' ⬝ᵥ r.z) * gath K x.2 c' r.start a) + t * (exp (v.1 c' ⬝ᵥ r.z) * gath K v.2 c' r.start a)) :=
      sum_le_sum fun c' _ => by rw [hn]; exact gath_le h0 h1 hx hv r.z (hrc c') n
    rw [sum_add_distrib, ← mul_sum, ← mul_sum] at k2
    simp only [R]; linarith
  have d : ∀ x : Par p m C, Allowed K x → 0 ≤ exp (-(exp (x.1 c ⬝ᵥ r.z) * val (x.2 c) o1)) - exp (-(exp (x.1 c ⬝ᵥ r.z) * val (x.2 c) o2)) := fun x hx => sub_nonneg.2 (exp_le_exp.2 (neg_le_neg (order x hx)))
  rw [E, E, E, gm_mul (exp_pos _).le (exp_pos _).le (d x hx) (d v hv), part_mid h1 hx hv, part_mid h1 hx hv]
  exact mul_le_mul (alive_between Rle) (range_between h0 h1 (nn x hx _) (order x hx) (nn v hv _) (order v hv)) (gm_nonneg (d x hx) (d v hv)) (exp_pos _).le

/-- **Kinds (ii) and (iii)**: a failure of a known cause that of its steps may strike only in one, `j`, at which a run of every cause that may strike in it starts; with a finite hazard in `j`, or an infinite one. The chance at the point between is at least the geometric mean. -/
theorem one_step (h0 : 0 < t) (h1 : t < 1) (hx : Allowed K x) (hv : Allowed K v) {r : CauseRow p m C} (hr : r.start = 0 ∨ ∀ c, K.cut c r.start) {a b j : Fin m} {c : Fin C}
    (hk : r.known = .failed a b {c}) (ha : r.start ≤ a) (haj : a ≤ j) (hjb : j ≤ b) (hj : ∀ i, a ≤ i → i ≤ b → i ≠ j → ¬K.may c i) (hcut : ∀ c', K.may c' j → K.cut c' j) :
    gm t (r.chance K x) (r.chance K v) ≤ r.chance K (mid t x v) := by
  have E : ∀ x : Par p m C, r.chance K x = r.upTo K x j * fail K x r.z j c := fun x => by
    unfold CauseRow.chance; rw [hk]
    simp only [sum_singleton]
    refine sum_eq_single j (fun i hi hij => ?_) fun h => absurd (mem_filter.2 ⟨mem_univ j, haj, Nat.lt_succ_of_le hjb⟩) h
    simp only [mem_filter, mem_univ, true_and] at hi
    have : haz K x r.z c i = 0 := by unfold haz; rw [ite_eq_right (hj i hi.1 (Nat.le_of_lt_succ hi.2) hij)]
    rw [fail, this]; simp
  have H : ∀ (x : Par p m C) c', haz K x r.z c' j = if K.may c' j then x.2 c' j * exp (x.1 c' ⬝ᵥ r.z) else 0 := fun x c' => by
    unfold haz
    by_cases hm : K.may c' j
    · have : rise K x.2 c' j = x.2 c' j := by unfold rise Steps.bef; rw [ite_eq_left (hcut c' hm)]; simp [val]
      rw [ite_eq_left hm, ite_eq_left hm, this, ite_self]
    · rw [ite_eq_right hm, ite_eq_right hm]
  have Hm : ∀ c', haz K (mid t x v) r.z c' j = gm t (haz K x r.z c' j) (haz K v r.z c' j) := fun c' => by
    rw [H, H, H]; split_ifs
    · rw [gm_mul (hx.1 _ _) (hv.1 _ _) (exp_pos _).le (exp_pos _).le, exp_mid]; rfl
    · rw [gm_zero_left h1]
  have ux := haz_nonneg hx r.z c j
  have uv := haz_nonneg hv r.z c j
  have M0 : gm t (haz K x r.z c j) (haz K v r.z c j) ≤ lam K (mid t x v) r.z j := by
    unfold lam; rw [← Hm c]
    exact single_le_sum (f := fun c' => haz K (mid t x v) r.z c' j) (fun c' _ => by rw [Hm]; exact gm_nonneg (haz_nonneg hx _ _ _) (haz_nonneg hv _ _ _)) (mem_univ c)
  have M1 : lam K (mid t x v) r.z j ≤ gm t (lam K x r.z j) (lam K v r.z j) := by
    unfold lam; rw [sum_congr rfl fun c' _ => Hm c']
    exact sum_gm _ _ _ h0 h1 (fun c' _ => haz_nonneg hx _ _ _) fun c' _ => haz_nonneg hv _ _ _
  have F : gm t (fail K x r.z j c) (fail K v r.z j c) ≤ fail K (mid t x v) r.z j c := by
    unfold fail past; rw [Hm c]
    by_cases hi : K.inf j
    · simp only [ite_eq_left hi, sub_zero, mul_one]; exact share_between h0 h1 ux (haz_le hx _ _ _) uv (haz_le hv _ _ _) M0 M1
    · simp only [ite_eq_right hi]; exact first_between h0 h1 ux (haz_le hx _ _ _) uv (haz_le hv _ _ _) M0 M1
  rw [E, E, E, gm_mul (upTo_nonneg hx r _) (upTo_nonneg hv r _) (fail_nonneg hx _ _ _) (fail_nonneg hv _ _ _)]
  exact mul_le_mul (alive_mid h0 h1 hx hv hr (ha.trans haj)) F (gm_nonneg (fail_nonneg hx _ _ _) (fail_nonneg hv _ _ _))
    ((gm_nonneg (upTo_nonneg hx r _) (upTo_nonneg hv r _)).trans (alive_mid h0 h1 hx hv hr (ha.trans haj)))

end Surpyval.SemiparametricCauses
