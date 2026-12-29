import SurpyvalProofs.SemiparametricCausesConcave

/-!
# Several causes: what the steps of the fit leave out, with late entry

**Theorem 3b** of `docs/proofs/semiparametric.rst`: if no failure of another cause, or of an unknown one, may lie in the interval of any failure whose age is not known, no baselines at all have a higher likelihood than the best that rise at the steps of the fit; with late entry the fit keeps for each cause every step that an interval of one of its failures covers.

All ends of the rows, in the order of age, are the positions `0, …, m`, and step `j` is the piece from position `j` to `j + 1`; a known age is a piece of its own, from just before the age to the age (`atom`). A baseline of cause `c` is any curve of its gathered hazard. The curves of all causes together are followed on a common clock, along which each has a rate (as on the clock that counts the hazards of all causes together): a curve that jumps rises on a stretch of the clock at one age. At one age the causes rise in fixed proportion.

* `late_steps_enough`: **Theorem 3b**; `late_lik_le`: the same of the log-likelihood.
-/

open Real Finset MeasureTheory
open scoped Matrix Classical

namespace Surpyval.SemiparametricCauses

open SemiparametricMeans

variable {p m C : ℕ} {ι : Type*}

/-! ## Any baselines -/

/-- Baselines of all causes: the clock at each position, and each cause's rate along it. -/
structure Baselines (C : ℕ) where
  clock : ℕ → ℝ
  mono : Monotone clock
  rate : Fin C → ℝ → ℝ
  nonneg : ∀ c s, 0 ≤ rate c s
  int : ∀ c a b, IntervalIntegrable (rate c) volume a b

/-- At a known age the causes rise in fixed proportion. -/
def Baselines.Together (B : Baselines C) (atom : ℕ → Prop) : Prop := ∀ j, atom j → ∀ c, ∃ k, ∀ s ∈ Set.Ioc (B.clock j) (B.clock (j + 1)), B.rate c s = k

/-- The hazard, along the clock, of the causes in `Q` for a unit with the covariates `z`. -/
noncomputable def Baselines.haz (B : Baselines C) (β : Fin C → Fin p → ℝ) (z : Fin p → ℝ) (Q : Finset (Fin C)) (s : ℝ) : ℝ := ∑ c ∈ Q, exp (β c ⬝ᵥ z) * B.rate c s

/-- The chance of what is known, given the entry: to be alive at a position is the exponential of minus all hazards since the entry, and the chance to fail of a cause is the integral of its hazard times the chance to be alive. -/
noncomputable def Baselines.chance (B : Baselines C) (β : Fin C → Fin p → ℝ) (r : CauseRow p m C) : ℝ :=
  match r.known with
  | .running stop => exp (-∫ s in B.clock r.start..B.clock stop, B.haz β r.z univ s)
  | .failed a b Q => ∫ s in B.clock a..B.clock (b + 1), B.haz β r.z Q s * exp (-∫ u in B.clock r.start..s, B.haz β r.z univ u)

/-- Step `j` lies in the interval of a failure that is, or may be, of cause `c`. -/
def Covered (D : ι → CauseRow p m C) (c : Fin C) (j : Fin m) : Prop := ∃ i a b Q, (D i).known = .failed a b Q ∧ c ∈ Q ∧ a ≤ j ∧ j ≤ b

/-- The condition of Theorems 3a and 3b: a failure's age is known, or its cause is and no failure of another cause, or of an unknown one, may lie in its interval. -/
def Apart (atom : ℕ → Prop) (D : ι → CauseRow p m C) : Prop :=
  ∀ i a b Q, (D i).known = .failed a b Q → (a = b ∧ atom a) ∨ ∃ c, Q = {c} ∧ ∀ k a' b' Q', (D k).known = .failed a' b' Q' → a' ≤ b → a ≤ b' → Q' = {c}

/-- The rows that make sense. -/
def CauseRow.Ordered (r : CauseRow p m C) : Prop :=
  match r.known with
  | .running stop => r.start ≤ stop ∧ stop ≤ m
  | .failed a b _ => r.start ≤ a ∧ a ≤ b

/-! ## Integrals of hazards -/

/-- The chance to fail is one less the chance to stay alive. -/
lemma integral_fail {f : ℝ → ℝ} {a b : ℝ} (hab : a ≤ b) (h0 : ∀ s, 0 ≤ f s) (hf : ∀ a b, IntervalIntegrable f volume a b) : ∫ s in a..b, f s * exp (-∫ u in a..s, f u) = 1 - exp (-∫ s in a..b, f s) := by
  set F : ℝ → ℝ := fun s => ∫ u in a..s, f u
  have ac : AbsolutelyContinuousOnInterval F a b := (hf a b).absolutelyContinuousOnInterval_intervalIntegral (c := a) (by simp)
  have lip : LipschitzOnWith 1 (fun x : ℝ => exp (-x)) (Set.Ici 0) := by
    refine Convex.lipschitzOnWith_of_nnNorm_hasDerivWithin_le (f' := fun x => -exp (-x)) (convex_Ici 0) (fun x _ => ?_) fun x hx => ?_
    · have := ((hasDerivAt_id x).neg.exp).hasDerivWithinAt (s := Set.Ici 0)
      simpa using this
    · rw [← NNReal.coe_le_coe]
      simp only [coe_nnNorm, norm_neg, norm_eq_abs, abs_exp, NNReal.coe_one]
      exact exp_le_one_iff.2 (neg_nonpos.2 hx)
  have maps : Set.MapsTo F (Set.uIcc a b) (Set.Ici 0) := fun s hs => by
    rw [Set.uIcc_of_le hab] at hs; exact intervalIntegral.integral_nonneg hs.1 fun u _ => h0 u
  have ac2 : AbsolutelyContinuousOnInterval (fun s => exp (-F s)) a b := lip.comp_absolutelyContinuousOnInterval maps ac
  have e := ac2.integral_deriv_eq_sub
  have e2 : ∫ s in a..b, deriv (fun s => exp (-F s)) s = ∫ s in a..b, -(f s * exp (-F s)) := by
    refine intervalIntegral.integral_congr_ae ?_
    filter_upwards [(hf a b).ae_hasDerivAt_integral] with s hs hsab
    have := (hs (Set.uIoc_subset_uIcc hsab) a (by simp)).neg.exp.deriv
    rw [show (fun s => exp (-F s)) = fun x => exp (-∫ t in a..x, f t) from rfl]
    refine this.trans ?_
    rw [mul_neg, mul_comm]; rfl
  have z : F a = 0 := intervalIntegral.integral_same
  rw [e2, intervalIntegral.integral_neg, z, neg_zero, exp_zero] at e
  linarith

section Integrals

variable (B : Baselines C) (β : Fin C → Fin p → ℝ) (z : Fin p → ℝ)

lemma bhaz_nonneg (Q : Finset (Fin C)) (s : ℝ) : 0 ≤ B.haz β z Q s := sum_nonneg fun c _ => mul_nonneg (exp_pos _).le (B.nonneg c s)

lemma bhaz_int (Q : Finset (Fin C)) (a b : ℝ) : IntervalIntegrable (B.haz β z Q) volume a b := by
  unfold Baselines.haz
  have := IntervalIntegrable.sum (μ := volume) (a := a) (b := b) Q (f := fun c s => exp (β c ⬝ᵥ z) * B.rate c s) fun c _ => (B.int c a b).const_mul _
  exact this.congr fun s _ => by simp

lemma bhaz_integral (Q : Finset (Fin C)) (a b : ℝ) : ∫ s in a..b, B.haz β z Q s = ∑ c ∈ Q, exp (β c ⬝ᵥ z) * ∫ s in a..b, B.rate c s := by
  unfold Baselines.haz
  rw [intervalIntegral.integral_finsetSum fun c _ => (B.int c a b).const_mul _]
  exact sum_congr rfl fun c _ => intervalIntegral.integral_const_mul _ _

lemma alive_cont (Q : Finset (Fin C)) (a : ℝ) : Continuous fun s => exp (-∫ u in a..s, B.haz β z Q u) :=
  continuous_exp.comp (intervalIntegral.continuous_primitive (bhaz_int B β z Q) a).neg

lemma fail_int (Q Q' : Finset (Fin C)) (r a b : ℝ) : IntervalIntegrable (fun s => B.haz β z Q s * exp (-∫ u in r..s, B.haz β z Q' u)) volume a b :=
  (bhaz_int B β z Q a b).mul_continuousOn (alive_cont B β z Q' r).continuousOn

end Integrals

/-! ## The rises that the fit keeps -/

/-- Every cause in every step, each in a run of its own: the parameters are then the rises themselves. -/
def every (m C : ℕ) : Steps m C := ⟨fun _ _ => True, fun _ _ => True, fun _ => False⟩

lemma haz_every (β : Fin C → Fin p → ℝ) (d : Fin C → Fin m → ℝ) (z : Fin p → ℝ) (c : Fin C) (j : Fin m) : haz (every m C) (β, d) z c j = d c j * exp (β c ⬝ᵥ z) := by
  simp [haz, every, rise, Steps.bef, val]

lemma allowed_every {β : Fin C → Fin p → ℝ} {d : Fin C → Fin m → ℝ} (h : ∀ c j, 0 ≤ d c j) : Allowed (every m C) (β, d) :=
  ⟨h, fun c j _ _ => by simpa [rise, Steps.bef, every, val] using h c j, fun j hj => hj.elim⟩

lemma past_every (x : Par p m C) (z : Fin p → ℝ) (j : Fin m) : past (every m C) x z j = exp (-lam (every m C) x z j) := by simp [past, every]

/-- What the fit keeps of the baselines: of each cause its rise over the steps that an interval of one of its failures covers. -/
noncomputable def kept (D : ι → CauseRow p m C) (B : Baselines C) (c : Fin C) (j : Fin m) : ℝ := if Covered D c j then ∫ s in B.clock j..B.clock (j + 1), B.rate c s else 0

variable {D : ι → CauseRow p m C} {B : Baselines C} {β : Fin C → Fin p → ℝ}

lemma piece_nonneg (B : Baselines C) (c : Fin C) (j : ℕ) : 0 ≤ ∫ s in B.clock j..B.clock (j + 1), B.rate c s :=
  intervalIntegral.integral_nonneg (B.mono (Nat.le_succ j)) fun s _ => B.nonneg c s

lemma kept_nonneg (D : ι → CauseRow p m C) (B : Baselines C) (c : Fin C) (j : Fin m) : 0 ≤ kept D B c j := by
  unfold kept; split_ifs
  · exact piece_nonneg B c j
  · exact le_rfl

lemma lam_kept_le (z : Fin p → ℝ) (j : Fin m) : lam (every m C) (β, kept D B) z j ≤ ∫ s in B.clock j..B.clock (j + 1), B.haz β z univ s := by
  rw [bhaz_integral]
  refine sum_le_sum fun c _ => ?_
  rw [haz_every, mul_comm]
  refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
  unfold kept; split_ifs
  · exact le_rfl
  · exact piece_nonneg B c j

/-- *A rise outside the intervals … only lowers such chances*: with the kept rises alone a unit is as likely to be alive, or more. -/
lemma alive_kept (r : CauseRow p m C) {k : ℕ} (h1 : r.start ≤ k) (h2 : k ≤ m) : exp (-∫ s in B.clock r.start..B.clock k, B.haz β r.z univ s) ≤ r.upTo (every m C) (β, kept D B) k := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le h1
  induction n with
  | zero =>
    have : (univ.filter fun j : Fin m => r.start ≤ (j : ℕ) ∧ (j : ℕ) < r.start + 0) = ∅ := filter_eq_empty_iff.2 fun j _ => by omega
    rw [CauseRow.upTo, this]; simp
  | succ n ih =>
    have hk : r.start + n < m := by omega
    have e := upTo_succ (K := every m C) r (β, kept D B) ⟨r.start + n, hk⟩ (Nat.le_add_right _ _)
    simp only at e
    rw [← add_assoc, e, past_every, ← intervalIntegral.integral_add_adjacent_intervals (bhaz_int B β r.z univ _ (B.clock (r.start + n))) (bhaz_int B β r.z univ _ _), neg_add, exp_add]
    exact mul_le_mul (ih (by omega) (by omega)) (exp_le_exp.2 (neg_le_neg (lam_kept_le r.z ⟨r.start + n, hk⟩))) (exp_pos _).le (upTo_nonneg (allowed_every (kept_nonneg D B)) r _)

/-- In a step of its interval a failure is as likely with the kept rises alone, or more, for a unit that reached the step. -/
lemma piece_le {atom : ℕ → Prop} (hB : B.Together atom) (hA : Apart atom D) {i : ι} {a b : Fin m} {Q : Finset (Fin C)} (hk : (D i).known = .failed a b Q) {j : Fin m} (h1 : a ≤ j) (h2 : j ≤ b) :
    ∫ s in B.clock j..B.clock (j + 1), B.haz β (D i).z Q s * exp (-∫ u in B.clock j..s, B.haz β (D i).z univ u) ≤ ∑ c ∈ Q, fail (every m C) (β, kept D B) (D i).z j c := by
  set z := (D i).z
  set p0 := B.clock j
  set p1 := B.clock (j + 1)
  have hp : p0 ≤ p1 := B.mono (Nat.le_succ j)
  have cov : ∀ c ∈ Q, Covered D c j := fun c hc => ⟨i, a, b, Q, hk, hc, h1, h2⟩
  set l := lam (every m C) (β, kept D B) z j with hl
  have al := allowed_every (β := β) (kept_nonneg D B)
  have l0 : 0 ≤ l := sum_nonneg fun c _ => haz_nonneg al z c j
  have R : ∑ c ∈ Q, fail (every m C) (β, kept D B) z j c = (∑ c ∈ Q, kept D B c j * exp (β c ⬝ᵥ z)) * ((1 - exp (-l)) / l) := by
    rw [sum_mul]; refine sum_congr rfl fun c _ => ?_
    unfold fail; rw [haz_every, past_every]; ring
  by_cases hat : atom j
  · -- a known age: the causes rise in fixed proportion
    choose k hk' using hB j hat
    set κ := ∑ c, exp (β c ⬝ᵥ z) * k c
    set q := ∑ c ∈ Q, exp (β c ⬝ᵥ z) * k c
    set w := p1 - p0
    have rint : ∀ c, ∫ s in p0..p1, B.rate c s = k c * w := fun c => by
      rw [intervalIntegral.integral_congr_uIoo (g := fun _ => k c) fun s hs => hk' c s (Set.Ioo_subset_Ioc_self (by rwa [Set.uIoo_of_le hp] at hs)), intervalIntegral.integral_const, smul_eq_mul, mul_comm]
    have kw : ∀ c, 0 ≤ k c * w := fun c => rint c ▸ piece_nonneg B c j
    have all : ∫ s in p0..p1, B.haz β z univ s = κ * w := by
      rw [bhaz_integral, sum_mul]; exact sum_congr rfl fun c _ => by rw [rint]; ring
    have one := integral_fail hp (bhaz_nonneg B β z univ) (bhaz_int B β z univ)
    rw [all] at one
    have qeq : q * w = ∑ c ∈ Q, kept D B c j * exp (β c ⬝ᵥ z) := by
      rw [sum_mul]; refine sum_congr rfl fun c hc => ?_
      unfold kept; rw [ite_eq_left (cov c hc), rint]; ring
    have ql : q * w ≤ l := by
      rw [qeq, hl, lam, sum_congr rfl fun c _ => haz_every β (kept D B) z c j]
      exact sum_le_sum_of_subset_of_nonneg (subset_univ Q) fun c _ _ => mul_nonneg (kept_nonneg D B c j) (exp_pos _).le
    have lk : l ≤ κ * w := by rw [← all]; exact lam_kept_le z j
    have q0 : 0 ≤ q * w := by rw [qeq]; exact sum_nonneg fun c _ => mul_nonneg (kept_nonneg D B c j) (exp_pos _).le
    -- the integral, by proportion
    have X : κ * ∫ s in p0..p1, B.haz β z Q s * exp (-∫ u in p0..s, B.haz β z univ u) = q * (1 - exp (-(κ * w))) := by
      rw [← one, ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul]
      refine intervalIntegral.integral_congr_uIoo fun s hs => ?_
      have hs' : s ∈ Set.Ioc p0 p1 := Set.Ioo_subset_Ioc_self (by rwa [Set.uIoo_of_le hp] at hs)
      have e1 : ∀ Q : Finset (Fin C), B.haz β z Q s = ∑ c ∈ Q, exp (β c ⬝ᵥ z) * k c := fun Q => sum_congr rfl fun c _ => by rw [hk' c s hs']
      simp only [e1]; ring
    rw [R, ← qeq]
    rcases l0.eq_or_lt with hl0 | hl0
    · -- no cause that may strike in the step rises
      have q1 : q * w = 0 := le_antisymm (hl0 ▸ ql) q0
      rw [q1, zero_mul]
      have z1 : ∫ s in p0..p1, B.haz β z Q s = 0 := by rw [bhaz_integral, ← q1, sum_mul]; exact sum_congr rfl fun c _ => by rw [rint]; ring
      rw [← z1]
      refine intervalIntegral.integral_mono_on hp (fail_int B β z Q univ _ _ _) (bhaz_int B β z Q _ _) fun s hs => ?_
      exact mul_le_of_le_one_right (bhaz_nonneg B β z Q s) (exp_le_one_iff.2 (neg_nonpos.2 (intervalIntegral.integral_nonneg hs.1 fun u _ => bhaz_nonneg B β z univ u)))
    · have kw0 : 0 < κ * w := hl0.trans_le lk
      have κ0 : κ ≠ 0 := left_ne_zero_of_mul kw0.ne'
      have w0 : w ≠ 0 := right_ne_zero_of_mul kw0.ne'
      have X2 : ∫ s in p0..p1, B.haz β z Q s * exp (-∫ u in p0..s, B.haz β z univ u) = q * w * ((1 - exp (-(κ * w))) / (κ * w)) := by
        rw [show q * w * ((1 - exp (-(κ * w))) / (κ * w)) = q * (1 - exp (-(κ * w))) / κ by field_simp, ← X, mul_div_cancel_left₀ _ κ0]
      rw [X2]; exact mul_le_mul_of_nonneg_left (mean_falls hl0 lk) q0
  · -- an interval: one cause alone may strike in the step
    obtain ⟨c, rfl, only⟩ := (hA i a b Q hk).resolve_left fun h => hat (by
      have := h.1; subst this
      have : a = j := le_antisymm h1 h2
      exact this ▸ h.2)
    have hc : ∀ c', c' ≠ c → kept D B c' j = 0 := fun c' hne => by
      unfold kept; rw [ite_eq_right]
      rintro ⟨k, a', b', Q', hk', hc', h1', h2'⟩
      have := only k a' b' Q' hk' (h1'.trans h2) (h1.trans h2')
      rw [this, mem_singleton] at hc'; exact hne hc'
    have le : l = kept D B c j * exp (β c ⬝ᵥ z) := by
      rw [hl, lam, sum_congr rfl fun c _ => haz_every β (kept D B) z c j]
      exact sum_eq_single c (fun c' _ h => by rw [hc c' h, zero_mul]) fun h => absurd (mem_univ c) h
    have Rv : ∑ c ∈ ({c} : Finset (Fin C)), fail (every m C) (β, kept D B) z j c = 1 - exp (-l) := by
      rw [R, sum_singleton, ← le]
      by_cases h0 : l = 0
      · rw [h0]; simp
      · field_simp
    have lv : l = ∫ s in p0..p1, B.haz β z {c} s := by
      rw [bhaz_integral, sum_singleton, le]; unfold kept; rw [ite_eq_left (cov c (mem_singleton_self c)), mul_comm]
    rw [Rv, lv, ← integral_fail hp (bhaz_nonneg B β z {c}) (bhaz_int B β z {c})]
    refine intervalIntegral.integral_mono_on hp (fail_int B β z _ _ _ _ _) (fail_int B β z _ _ _ _ _) fun s hs => ?_
    refine mul_le_mul_of_nonneg_left (exp_le_exp.2 (neg_le_neg ?_)) (bhaz_nonneg B β z _ s)
    exact intervalIntegral.integral_mono_on hs.1 (bhaz_int B β z _ _ _) (bhaz_int B β z _ _ _) fun u _ => sum_le_sum_of_subset_of_nonneg (subset_univ _) fun c _ _ => mul_nonneg (exp_pos _).le (B.nonneg c u)

/-- With the kept rises alone no row is less likely. -/
theorem kept_enough {atom : ℕ → Prop} (hD : ∀ i, (D i).Ordered) (hB : B.Together atom) (hA : Apart atom D) (i : ι) : B.chance β (D i) ≤ (D i).chance (every m C) (β, kept D B) := by
  have ho := hD i
  unfold CauseRow.Ordered at ho
  unfold Baselines.chance CauseRow.chance
  rcases hk : (D i).known with stop | ⟨a, b, Q⟩
  · rw [hk] at ho; exact alive_kept (D i) ho.1 ho.2
  · rw [hk] at ho
    simp only
    set r := D i
    set f : ℝ → ℝ := fun s => B.haz β r.z Q s * exp (-∫ u in B.clock r.start..s, B.haz β r.z univ u)
    have fi : ∀ x y, IntervalIntegrable f volume x y := fun x y => fail_int B β r.z Q univ _ x y
    obtain ⟨n, hn⟩ := Nat.exists_eq_add_of_le (show (a : ℕ) ≤ b from ho.2)
    have key : ∀ q ≤ n + 1, ∫ s in B.clock a..B.clock (a + q), f s ≤ ∑ j ∈ univ.filter fun j : Fin m => (a : ℕ) ≤ j ∧ (j : ℕ) < a + q, ∑ c ∈ Q, r.upTo (every m C) (β, kept D B) j * fail (every m C) (β, kept D B) r.z j c := fun q => by
      induction q with
      | zero => intro _; rw [add_zero, intervalIntegral.integral_same]; exact (sum_eq_zero fun j hj => by simp only [mem_filter, mem_univ, true_and] at hj; omega).ge
      | succ q ih =>
        intro hq
        have hb := b.2
        have hj : (a : ℕ) + q < m := by omega
        set j : Fin m := ⟨a + q, hj⟩
        have sj : r.start ≤ (j : ℕ) := (show r.start ≤ (a : ℕ) from ho.1).trans (Nat.le_add_right _ _)
        rw [← add_assoc, steps_succ (by omega) hj, sum_insert (by simp), ← intervalIntegral.integral_add_adjacent_intervals (fi _ (B.clock (a + q))) (fi _ _), add_comm]
        refine add_le_add ?_ (ih (by omega))
        have split : ∫ s in B.clock (a + q)..B.clock (a + q + 1), f s = exp (-∫ s in B.clock r.start..B.clock j, B.haz β r.z univ s) * ∫ s in B.clock j..B.clock (j + 1), B.haz β r.z Q s * exp (-∫ u in B.clock j..s, B.haz β r.z univ u) := by
          rw [← intervalIntegral.integral_const_mul]
          refine intervalIntegral.integral_congr fun s _ => ?_
          simp only [f]
          rw [← intervalIntegral.integral_add_adjacent_intervals (bhaz_int B β r.z univ _ (B.clock j)) (bhaz_int B β r.z univ _ s), neg_add, exp_add]; ring
        rw [split, ← mul_sum]
        have h1 : a ≤ j := Fin.le_def.2 (Nat.le_add_right _ _)
        have h2 : j ≤ b := Fin.le_def.2 (by change (a : ℕ) + q ≤ b; omega)
        have nn : 0 ≤ ∫ s in B.clock j..B.clock (j + 1), B.haz β r.z Q s * exp (-∫ u in B.clock j..s, B.haz β r.z univ u) :=
          intervalIntegral.integral_nonneg (B.mono (Nat.le_succ _)) fun s _ => mul_nonneg (bhaz_nonneg B β r.z Q s) (exp_pos _).le
        exact mul_le_mul (alive_kept r sj j.2.le) (piece_le hB hA hk h1 h2) nn (upTo_nonneg (allowed_every (kept_nonneg D B)) r _)
    have := key (n + 1) le_rfl
    rw [show (b : ℕ) + 1 = a + (n + 1) by omega]; exact this

/-! ## The steps of a fit -/

/-- What cause `c` has gathered in the run before step `k`, if its rises are `d`. -/
noncomputable def acc (K : Steps m C) (d : Fin C → Fin m → ℝ) (c : Fin C) : ℕ → ℝ
  | 0 => 0
  | k + 1 => (if h : ∃ hk : k < m, K.may c ⟨k, hk⟩ then d c ⟨k, h.1⟩ else 0) + if K.cut c k then 0 else acc K d c k

/-- Any rises, at the steps that a fit gives each cause, are parameters of the fit, and give every row the same chance. -/
theorem rises_are_parameters (K : Steps m C) (hi : ∀ j, ¬K.inf j) (β : Fin C → Fin p → ℝ) {d : Fin C → Fin m → ℝ} (h0 : ∀ c j, 0 ≤ d c j) (hs : ∀ c j, ¬K.may c j → d c j = 0) :
    ∃ y, Allowed K (β, y) ∧ ∀ r : CauseRow p m C, r.chance K (β, y) = r.chance (every m C) (β, d) := by
  set y : Fin C → Fin m → ℝ := fun c j => acc K d c (j + 1)
  have a0 : ∀ c k, 0 ≤ acc K d c k := fun c k => by
    induction k with
    | zero => exact le_rfl
    | succ k ih => simp only [acc]; refine add_nonneg ?_ ?_ <;> split_ifs <;> first | exact h0 _ _ | exact ih | exact le_rfl
  have v : ∀ c k, val (y c) (K.cur c k) = acc K d c k := fun c k => by
    induction k with
    | zero => rfl
    | succ k ih =>
      by_cases h : ∃ hk : k < m, K.may c ⟨k, hk⟩
      · simp only [Steps.cur]; rw [dite_eq_left h]; rfl
      · simp only [Steps.cur, acc]; rw [dite_eq_right h, dite_eq_right h, zero_add]
        split_ifs
        · rfl
        · exact ih
  have rs : ∀ c j, K.may c j → rise K y c j = d c j := fun c j hm => by
    have e : y c j = d c j + if K.cut c j then 0 else acc K d c j := by
      change acc K d c (j + 1) = _
      simp only [acc]; rw [dite_eq_left ⟨j.2, hm⟩]
    rw [rise, e, Steps.bef]
    split_ifs
    · simp [val]
    · rw [v]; ring
  refine ⟨y, ⟨fun c j => a0 c _, fun c j hm _ => by rw [rs c j hm]; exact h0 c j, fun j hj => absurd hj (hi j)⟩, fun r => ?_⟩
  have hz : ∀ z c j, haz K (β, y) z c j = haz (every m C) (β, d) z c j := fun z c j => by
    rw [haz_every, haz]
    by_cases hm : K.may c j
    · rw [ite_eq_left hm, ite_eq_right (hi j)]; simp only; rw [rs c j hm]
    · rw [ite_eq_right hm, hs c j hm, zero_mul]
  have hl : ∀ z j, lam K (β, y) z j = lam (every m C) (β, d) z j := fun z j => sum_congr rfl fun c _ => hz z c j
  have hp : ∀ z j, past K (β, y) z j = past (every m C) (β, d) z j := fun z j => by rw [past_every, past, ite_eq_right (hi j), hl]
  have hf : ∀ z j c, fail K (β, y) z j c = fail (every m C) (β, d) z j c := fun z j c => by unfold fail; rw [hz, hl, hp]
  have hu : ∀ k, r.upTo K (β, y) k = r.upTo (every m C) (β, d) k := fun k => prod_congr rfl fun j _ => hp r.z j
  unfold CauseRow.chance
  rcases r.known with stop | ⟨a, b, Q⟩
  · exact hu stop
  · exact sum_congr rfl fun j _ => sum_congr rfl fun c _ => by rw [hu, hf]

/-- **Theorem 3b** of semiparametric.rst. Let no failure of another cause, or of an unknown one, possibly lie in the interval of any failure whose age is not known (`Apart`), and let the fit keep for each cause every step that an interval of one of its failures covers. Then for any baselines, and any coefficients, the fit has baselines under which every row is as likely, or more. -/
theorem late_steps_enough {atom : ℕ → Prop} (hD : ∀ i, (D i).Ordered) (hA : Apart atom D) (K : Steps m C) (hi : ∀ j, ¬K.inf j) (hK : ∀ c j, Covered D c j → K.may c j)
    (B : Baselines C) (hB : B.Together atom) (β : Fin C → Fin p → ℝ) : ∃ y, Allowed K (β, y) ∧ ∀ i, B.chance β (D i) ≤ (D i).chance K (β, y) := by
  obtain ⟨y, h1, h2⟩ := rises_are_parameters K hi β (kept_nonneg D B) fun c j h => by unfold kept; rw [ite_eq_right fun hc => h (hK c j hc)]
  exact ⟨y, h1, fun i => by rw [h2]; exact kept_enough hD hB hA i⟩

/-- **Theorem 3b** of semiparametric.rst: *no baselines have a higher likelihood than the best that rise at the steps of the fit.* -/
theorem late_lik_le [Fintype ι] {atom : ℕ → Prop} (hD : ∀ i, (D i).Ordered) (hn : ∀ i, 0 ≤ (D i).n) (hA : Apart atom D) (K : Steps m C) (hi : ∀ j, ¬K.inf j) (hK : ∀ c j, Covered D c j → K.may c j)
    {B : Baselines C} (hB : B.Together atom) {β : Fin C → Fin p → ℝ} (pos : ∀ i, 0 < B.chance β (D i)) : ∃ y, Fine K D (β, y) ∧ ∑ i, (D i).n * log (B.chance β (D i)) ≤ causeLik K D (β, y) := by
  obtain ⟨y, h1, h2⟩ := late_steps_enough hD hA K hi hK B hB β
  exact ⟨y, ⟨h1, fun i => (pos i).trans_le (h2 i)⟩, sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (log_le_log (pos i) (h2 i)) (hn i)⟩

end Surpyval.SemiparametricCauses

#print axioms Surpyval.SemiparametricCauses.late_steps_enough
#print axioms Surpyval.SemiparametricCauses.late_lik_le
