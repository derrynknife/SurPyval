import SurpyvalProofs.NonparametricData

/-!
# Masses on sets: the best of all distributions

**Lemma 1 and Theorems 1, 2, 3 and 5** of `docs/proofs/nonparametric.rst`: `Turnbull` without truncation, `BivariateTurnbull`, and competing risks with ranges. The rows are any
measurable sets of any space, and the rival is any probability measure on it.

* `exists_points`, `masses_enough`: Lemma 1. Finitely many points are enough.
* `exists_setBest`: Theorem 1. There is always a best answer.
* `same_chances`, `best_of_same_chances`, `no_lower_peak`, `log_setLik_concave`: Theorem 2.
* `ceiling`, `log_ceiling`, `best_iff_gain`: Theorem 3, the ceiling over every distribution from any fit in hand.
* `turnbull_unique`: Theorem 5. For one lifetime the masses of the innermost intervals are the same at every best answer.
-/

open MeasureTheory Set

namespace Surpyval.NP

variable {ι : Type*} [Fintype ι] {X : Type*} [MeasurableSpace X] {B : ι → Set X} {n : ι → ℝ} {P Q : Measure X}

/-! ## Lemma 1 -/

omit [MeasurableSpace X] in
/-- There are such points. -/
theorem exists_points (B : ι → Set X) : ∃ T : Finset X, IsPoints B T := by
  classical
  have hfin : (range (seen B)).Finite := Set.toFinite _
  let M : Set (Set ι) := {S | Maximal (· ∈ range (seen B)) S}
  have hM : M.Finite := hfin.subset fun S hS => hS.prop
  have hr : ∀ S ∈ M, ∃ x, seen B x = S := fun S hS => hS.prop
  rcases isEmpty_or_nonempty X with hX | hX
  · exact ⟨∅, fun x => (IsEmpty.false x).elim, fun y => (IsEmpty.false y).elim, fun y => (IsEmpty.false y).elim⟩
  choose! rep hrep using hr
  refine ⟨hM.toFinset.image rep, ?_, ?_, ?_⟩
  · intro x
    obtain ⟨S, hS, hmax⟩ := hfin.exists_le_maximal (mem_range_self (f := seen B) x)
    exact ⟨rep S, Finset.mem_image_of_mem _ (hM.mem_toFinset.2 hmax), by rw [hrep S hmax]; exact hS⟩
  · intro y hy x hx
    obtain ⟨S, hS, rfl⟩ := Finset.mem_image.1 hy
    have hS := hM.mem_toFinset.1 hS
    rw [hrep S hS] at hx ⊢
    exact (hS.eq_of_le (mem_range_self x) hx).symm
  · intro y hy z hz h
    obtain ⟨S, hS, rfl⟩ := Finset.mem_image.1 hy
    obtain ⟨S', hS', rfl⟩ := Finset.mem_image.1 hz
    rw [hrep S (hM.mem_toFinset.1 hS), hrep S' (hM.mem_toFinset.1 hS')] at h
    rw [h]

/-- The points that the same rows hold can be measured, and so can any union of such sets. -/
lemma measurableSet_seen (hB : ∀ i, MeasurableSet (B i)) (U : Set (Set ι)) : MeasurableSet {x | seen B x ∈ U} := by
  have one : ∀ S : Set ι, MeasurableSet {x | seen B x = S} := fun S => by
    have : {x | seen B x = S} = ⋂ i, {x | x ∈ B i ↔ i ∈ S} := by ext x; simp [seen, Set.ext_iff]
    rw [this]
    refine MeasurableSet.iInter fun i => ?_
    by_cases h : i ∈ S
    · simpa [h] using hB i
    · have e : {x | x ∈ B i ↔ i ∈ S} = (B i)ᶜ := by ext x; simp [h]
      rw [e]; exact (hB i).compl
  have : {x | seen B x ∈ U} = ⋃ S ∈ U, {x | seen B x = S} := by ext x; simp
  rw [this]
  exact MeasurableSet.biUnion (Set.toFinite U).countable fun S _ => one S

open Classical in
lemma masses_real {T : Finset X} {p : T → ℝ} (hp : ∀ y, 0 ≤ p y) {A : Set X} (hA : MeasurableSet A) :
    (masses T p).real A = ∑ y : T, if (y : X) ∈ A then p y else 0 := by
  rw [masses, measureReal_def, sum_apply, ENNReal.toReal_sum]
  · refine Finset.sum_congr rfl fun y _ => ?_
    by_cases h : (y : X) ∈ A <;> simp [Measure.dirac_apply' _ hA, h, hp y]
  · intro y _
    exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top (measure_ne_top _ _)

lemma isProb_masses {T : Finset X} {p : T → ℝ} (hp : IsMasses p) : IsProbabilityMeasure (masses T p) := by
  refine ⟨?_⟩
  have h := masses_real hp.1 (T := T) MeasurableSet.univ
  simp only [mem_univ, ite_true, hp.2] at h
  rw [measureReal_def, ENNReal.toReal_eq_one_iff] at h
  exact h

lemma setLik_mono (hn : ∀ i, 0 ≤ n i) (h : ∀ i, P.real (B i) ≤ Q.real (B i)) : setLik B n P ≤ setLik B n Q :=
  Finset.prod_le_prod₀ (fun _ _ => Real.rpow_nonneg measureReal_nonneg _) fun i _ =>
    Real.rpow_le_rpow measureReal_nonneg (h i) (hn i)

/-- **Lemma 1.** For every distribution there is one with masses on the chosen points only that gives no row a lower chance. -/
theorem masses_enough (hB : ∀ i, MeasurableSet (B i)) {T : Finset X} (hT : ∀ x, ∃ y ∈ T, seen B x ⊆ seen B y)
    (P : Measure X) [IsProbabilityMeasure P] :
    ∃ p : T → ℝ, IsMasses p ∧ ∀ i, P.real (B i) ≤ (masses T p).real (B i) := by
  classical
  -- where the mass at `x` is moved to: it depends on the rows that hold `x` only
  have hr : ∀ S ∈ range (seen B), ∃ y : T, S ⊆ seen B y := by
    rintro _ ⟨x, rfl⟩; obtain ⟨y, hy, h⟩ := hT x; exact ⟨⟨y, hy⟩, h⟩
  have hX : Nonempty X := by
    by_contra h
    rw [not_nonempty_iff] at h
    have := measure_univ (μ := P); rw [univ_eq_empty_iff.2 h, measure_empty] at this; exact zero_ne_one this
  have : Nonempty T := by obtain ⟨y, hy, _⟩ := hT hX.some; exact ⟨⟨y, hy⟩⟩
  choose! go hgo using hr
  let C : T → Set X := fun y => {x | go (seen B x) = y}
  have hC : ∀ y, MeasurableSet (C y) := fun y => measurableSet_seen hB {S | go S = y}
  have hd : Pairwise (Function.onFun Disjoint C) := fun y z hyz => disjoint_left.2 fun x h1 h2 => hyz (h1.symm.trans h2)
  have hU : (⋃ y, C y) = univ := by ext x; simp [C]
  refine ⟨fun y => P.real (C y), ⟨fun y => measureReal_nonneg, ?_⟩, fun i => ?_⟩
  · rw [← measureReal_iUnion_fintype hd hC, hU]; simp
  · rw [masses_real (fun y => measureReal_nonneg) (hB i), ← Finset.sum_filter]
    refine le_trans (measureReal_mono (s₂ := ⋃ y ∈ Finset.univ.filter fun y : T => (y : X) ∈ B i, C y) (fun x hx => ?_) (measure_ne_top P _))
      (measureReal_biUnion_finset_le _ _)
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, mem_iUnion, exists_prop]
    exact ⟨go (seen B x), hgo _ (mem_range_self x) hx, rfl⟩

/-! ## Theorem 1 -/

lemma isCompact_masses (κ : Type*) [Fintype κ] : IsCompact {p : κ → ℝ | IsMasses p} := by
  refine (isCompact_univ_pi fun _ : κ => isCompact_Icc (a := (0 : ℝ)) (b := 1)).of_isClosed_subset ?_ fun p hp y _ => ?_
  · have e : {p : κ → ℝ | IsMasses p} = (⋂ y, {p | 0 ≤ p y}) ∩ {p | ∑ y, p y = 1} := by ext p; simp [IsMasses]
    rw [e]
    exact (isClosed_iInter fun y => isClosed_le continuous_const (continuous_apply y)).inter
      (isClosed_eq (continuous_finsetSum _ fun y _ => continuous_apply y) continuous_const)
  · exact ⟨hp.1 y, hp.2 ▸ Finset.single_le_sum (fun z _ => hp.1 z) (Finset.mem_univ y)⟩

/-- **Theorem 1.** There is always a best answer, with masses on the chosen points. -/
theorem exists_setBest (hB : ∀ i, MeasurableSet (B i)) (hn : ∀ i, 0 < n i) [Nonempty X] {T : Finset X}
    (hT : ∀ x, ∃ y ∈ T, seen B x ⊆ seen B y) : ∃ p : T → ℝ, IsMasses p ∧ SetBest B n (masses T p) := by
  classical
  have hne : {p : T → ℝ | IsMasses p}.Nonempty := by
    obtain ⟨y, hy, _⟩ := hT (Classical.arbitrary X)
    exact ⟨Pi.single ⟨y, hy⟩ 1, fun z => by by_cases h : z = ⟨y, hy⟩ <;> simp [h], by simp⟩
  have hc : ContinuousOn (fun p : T → ℝ => ∏ i, (∑ y : T, if (y : X) ∈ B i then p y else 0) ^ n i) {p | IsMasses p} := by
    refine Continuous.continuousOn (continuous_finsetProd _ fun i _ => ?_)
    refine Continuous.rpow_const (continuous_finsetSum _ fun y _ => ?_) fun _ => Or.inr (hn i).le
    split_ifs <;> fun_prop
  obtain ⟨p, hp, hmax⟩ := (isCompact_masses T).exists_isMaxOn hne hc
  have e : ∀ q : T → ℝ, IsMasses q → setLik B n (masses T q) = ∏ i, (∑ y : T, if (y : X) ∈ B i then q y else 0) ^ n i := fun q hq =>
    Finset.prod_congr rfl fun i _ => by rw [masses_real hq.1 (hB i)]
  refine ⟨p, hp, isProb_masses hp, fun Q hQ => ?_⟩
  obtain ⟨q, hq, hle⟩ := masses_enough hB hT Q
  refine (setLik_mono (fun i => (hn i).le) hle).trans ?_
  rw [e q hq, e p hp]
  exact hmax hq

/-! ## Theorem 2 -/

/-- A mix of two distributions. -/
noncomputable def mix (t : ℝ) (P Q : Measure X) : Measure X := ENNReal.ofReal (1 - t) • P + ENNReal.ofReal t • Q

lemma mix_real [IsFiniteMeasure P] [IsFiniteMeasure Q] {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) (A : Set X) :
    (mix t P Q).real A = (1 - t) * P.real A + t * Q.real A := by
  rw [mix, measureReal_add_apply (ENNReal.mul_ne_top ENNReal.ofReal_ne_top (measure_ne_top _ _))
    (ENNReal.mul_ne_top ENNReal.ofReal_ne_top (measure_ne_top _ _)), measureReal_ennreal_smul_apply,
    measureReal_ennreal_smul_apply, ENNReal.toReal_ofReal (sub_nonneg.2 h1), ENNReal.toReal_ofReal h0]

lemma isProb_mix [IsProbabilityMeasure P] [IsProbabilityMeasure Q] {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) :
    IsProbabilityMeasure (mix t P Q) :=
  ⟨by simp [mix, ← ENNReal.ofReal_add (sub_nonneg.2 h1) h0]⟩

lemma log_mix {a b t : ℝ} (ha : 0 < a) (hb : 0 < b) (h0 : 0 ≤ t) (h1 : t ≤ 1) :
    (1 - t) * Real.log a + t * Real.log b ≤ Real.log ((1 - t) * a + t * b) := by
  simpa only [smul_eq_mul] using strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 ha) (mem_Ioi.2 hb) (sub_nonneg.2 h1) h0 (by ring)

lemma log_half {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (h : a ≠ b) :
    (1 - 1 / 2) * Real.log a + 1 / 2 * Real.log b < Real.log ((1 - 1 / 2) * a + 1 / 2 * b) := by
  simpa only [smul_eq_mul] using strictConcaveOn_log_Ioi.2 (mem_Ioi.2 ha) (mem_Ioi.2 hb) h (show (0 : ℝ) < 1 - 1 / 2 by norm_num)
    (show (0 : ℝ) < 1 / 2 by norm_num) (by ring)

/-- The log-likelihood is concave, between any two distributions that give every row a chance. -/
theorem log_setLik_concave (hn : ∀ i, 0 ≤ n i) [IsProbabilityMeasure P] [IsProbabilityMeasure Q] (hP : ∀ i, 0 < P.real (B i))
    (hQ : ∀ i, 0 < Q.real (B i)) {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) :
    (1 - t) * Real.log (setLik B n P) + t * Real.log (setLik B n Q) ≤ Real.log (setLik B n (mix t P Q)) := by
  have hM : ∀ i, 0 < (mix t P Q).real (B i) := fun i => by
    rw [mix_real h0 h1]
    rcases h0.eq_or_lt with e | h0
    · simpa [← e] using hP i
    · exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.2 h1) (hP i).le) (mul_pos h0 (hQ i))
  rw [log_setLik _ _ _ hP, log_setLik _ _ _ hQ, log_setLik _ _ _ hM, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have := log_mix (hP i) (hQ i) h0 h1
  rw [mix_real h0 h1]
  nlinarith [mul_le_mul_of_nonneg_left this (hn i)]

lemma setLik_pos (h : ∀ i, 0 < P.real (B i)) : 0 < setLik B n P := Finset.prod_pos fun i _ => Real.rpow_pos_of_pos (h i) _

lemma pos_of_setLik (hn : ∀ i, 0 < n i) (h : 0 < setLik B n P) (i : ι) : 0 < P.real (B i) := by
  refine lt_of_le_of_ne measureReal_nonneg fun e => h.ne' (Finset.prod_eq_zero (Finset.mem_univ i) ?_)
  rw [← e, Real.zero_rpow (hn i).ne']

/-- **There is no lower peak**: from any distribution that is less likely than another, every step towards that one makes the rows more likely. -/
theorem no_lower_peak (hn : ∀ i, 0 < n i) [IsProbabilityMeasure P] [IsProbabilityMeasure Q] (h : setLik B n P < setLik B n Q)
    {t : ℝ} (h0 : 0 < t) (h1 : t ≤ 1) : setLik B n P < setLik B n (mix t P Q) := by
  have q0 : 0 < setLik B n Q := lt_of_le_of_lt (Finset.prod_nonneg fun i _ => Real.rpow_nonneg measureReal_nonneg _) h
  have hQ := pos_of_setLik hn q0
  by_cases hP : ∀ i, 0 < P.real (B i)
  · have p0 := setLik_pos (n := n) hP
    have hM : 0 < setLik B n (mix t P Q) := setLik_pos fun i => by
      rw [mix_real h0.le h1]; exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.2 h1) (hP i).le) (mul_pos h0 (hQ i))
    rw [← Real.log_lt_log_iff p0 hM]
    have a := log_setLik_concave (fun i => (hn i).le) hP hQ h0.le h1
    have b := Real.log_lt_log p0 h
    nlinarith
  · push Not at hP
    obtain ⟨i, hi⟩ := hP
    have e : setLik B n P = 0 := Finset.prod_eq_zero (Finset.mem_univ i) (by
      rw [le_antisymm hi measureReal_nonneg, Real.zero_rpow (hn i).ne'])
    rw [e]
    exact setLik_pos fun j => by
      rw [mix_real h0.le h1]
      exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.2 h1) measureReal_nonneg) (mul_pos h0 (hQ j))

/-- A best answer gives every row a chance. -/
lemma best_pos (hB : ∀ i, MeasurableSet (B i)) (hn : ∀ i, 0 < n i) (hne : ∀ i, (B i).Nonempty) (hP : SetBest B n P) (i : ι) :
    0 < P.real (B i) := by
  classical
  choose x hx using hne
  have : Nonempty ι := ⟨i⟩
  -- equal masses on one point of each row
  let R : Measure X := ∑ j : ι, (Fintype.card ι : ENNReal)⁻¹ • Measure.dirac (x j)
  have hR : IsProbabilityMeasure R := ⟨by
    simp [R, ENNReal.mul_inv_cancel (Nat.cast_ne_zero.2 Fintype.card_ne_zero) (ENNReal.natCast_ne_top _)]⟩
  have hRpos : ∀ j, 0 < R.real (B j) := fun j => by
    rw [measureReal_def, ENNReal.toReal_pos_iff]
    refine ⟨?_, measure_lt_top _ _⟩
    have : (Fintype.card ι : ENNReal)⁻¹ * Measure.dirac (x j) (B j) ≤ R (B j) := by
      rw [sum_apply]
      exact Finset.single_le_sum (f := fun k => ((Fintype.card ι : ENNReal)⁻¹ • Measure.dirac (x k)) (B j)) (fun _ _ => zero_le) (Finset.mem_univ j)
    refine lt_of_lt_of_le ?_ this
    rw [Measure.dirac_apply' _ (hB j), indicator_of_mem (hx j)]
    simp
  exact pos_of_setLik hn ((setLik_pos hRpos).trans_le (hP.2 R hR)) i

/-- **Theorem 2.** The chance of each row is the same at every best answer. -/
theorem same_chances (hB : ∀ i, MeasurableSet (B i)) (hn : ∀ i, 0 < n i) (hne : ∀ i, (B i).Nonempty) (hP : SetBest B n P)
    (hQ : SetBest B n Q) (i : ι) : P.real (B i) = Q.real (B i) := by
  have := hP.1; have := hQ.1
  have pP := best_pos hB hn hne hP
  have pQ := best_pos hB hn hne hQ
  by_contra hd
  have e : setLik B n P = setLik B n Q := le_antisymm (hQ.2 P hP.1) (hP.2 Q hQ.1)
  have h0 : (0 : ℝ) ≤ 1 / 2 := by norm_num
  have h1 : (1 / 2 : ℝ) ≤ 1 := by norm_num
  have hM : ∀ j, 0 < (mix (1 / 2) P Q).real (B j) := fun j => by
    rw [mix_real h0 h1]; have := pP j; have := pQ j; linarith
  refine (hP.2 (mix (1 / 2) P Q) (isProb_mix h0 h1)).not_gt ?_
  rw [← Real.log_lt_log_iff (setLik_pos pP) (setLik_pos hM)]
  have e' : Real.log (setLik B n P) = (1 - 1 / 2) * Real.log (setLik B n P) + 1 / 2 * Real.log (setLik B n Q) := by rw [← e]; ring
  rw [e', log_setLik _ _ _ pP, log_setLik _ _ _ pQ, log_setLik _ _ _ hM, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_lt_sum (fun j _ => ?_) ⟨i, Finset.mem_univ _, ?_⟩
  · have := log_mix (pP j) (pQ j) h0 h1
    rw [mix_real h0 h1]; nlinarith [mul_le_mul_of_nonneg_left this (hn j).le]
  · have := log_half (pP i) (pQ i) hd
    rw [mix_real h0 h1]; nlinarith [mul_lt_mul_of_pos_left this (hn i)]

/-- And every distribution that gives the rows those chances is a best answer. -/
theorem best_of_same_chances (hP : SetBest B n P) (hQ : IsProbabilityMeasure Q) (h : ∀ i, Q.real (B i) = P.real (B i)) :
    SetBest B n Q := by
  have : setLik B n Q = setLik B n P := Finset.prod_congr rfl fun i _ => by rw [h i]
  exact ⟨hQ, fun R hR => this ▸ hP.2 R hR⟩

/-! ## Theorem 3 -/

lemma sum_gain [IsFiniteMeasure P] [IsProbabilityMeasure Q] (hB : ∀ i, MeasurableSet (B i)) {M : ℝ} (hM : ∀ x, gain B n P x ≤ M) :
    ∑ i, n i / P.real (B i) * Q.real (B i) ≤ M := by
  classical
  have e : ∀ x, gain B n P x = ∑ i, (B i).indicator (fun _ => n i / P.real (B i)) x := fun x =>
    Finset.sum_congr rfl fun i _ => by rw [indicator_apply]
  have hi : ∀ i, Integrable ((B i).indicator fun _ => n i / P.real (B i)) Q := fun i => (integrable_const _).indicator (hB i)
  have h1 : ∫ x, gain B n P x ∂Q = ∑ i, n i / P.real (B i) * Q.real (B i) := by
    simp_rw [e]
    rw [integral_finsetSum _ fun i _ => hi i]
    exact Finset.sum_congr rfl fun i _ => by rw [integral_indicator_const _ (hB i), smul_eq_mul, mul_comm]
  rw [← h1]
  have h2 : Integrable (gain B n P) Q := by
    rw [show gain B n P = fun x => ∑ i, (B i).indicator (fun _ => n i / P.real (B i)) x from funext e]
    exact integrable_finsetSum _ fun i _ => hi i
  calc ∫ x, gain B n P x ∂Q ≤ ∫ _, M ∂Q := integral_mono h2 (integrable_const _) hM
    _ = M := by simp

/-- **Theorem 3, the ceiling.** From any fit `P` in hand that gives every row a chance: if `M` is no less than `G` at any point, every distribution is at most
`exp (M - N)` times as likely. A rival that gives some row the chance 0 is covered too. -/
theorem ceiling (hB : ∀ i, MeasurableSet (B i)) (hn : ∀ i, 0 ≤ n i) [IsProbabilityMeasure P] (hP : ∀ i, 0 < P.real (B i)) {M : ℝ}
    (hM : ∀ x, gain B n P x ≤ M) (Q : Measure X) [IsProbabilityMeasure Q] :
    setLik B n Q ≤ setLik B n P * Real.exp (M - ∑ i, n i) := by
  have h1 : ∀ i, Q.real (B i) ^ n i ≤ P.real (B i) ^ n i * Real.exp (n i / P.real (B i) * Q.real (B i) - n i) := fun i => by
    have a := Real.add_one_le_exp (Q.real (B i) / P.real (B i) - 1)
    have q0 : 0 ≤ Q.real (B i) / P.real (B i) := div_nonneg measureReal_nonneg (hP i).le
    calc Q.real (B i) ^ n i = P.real (B i) ^ n i * (Q.real (B i) / P.real (B i)) ^ n i := by
          rw [← Real.mul_rpow (hP i).le q0, mul_div_cancel₀ _ (hP i).ne']
      _ ≤ P.real (B i) ^ n i * Real.exp (Q.real (B i) / P.real (B i) - 1) ^ n i :=
          mul_le_mul_of_nonneg_left (Real.rpow_le_rpow q0 (by linarith) (hn i)) (Real.rpow_nonneg (hP i).le _)
      _ = _ := by rw [← Real.exp_mul]; congr 2; ring
  calc setLik B n Q ≤ ∏ i, P.real (B i) ^ n i * Real.exp (n i / P.real (B i) * Q.real (B i) - n i) :=
        Finset.prod_le_prod₀ (fun i _ => Real.rpow_nonneg measureReal_nonneg _) fun i _ => h1 i
    _ = setLik B n P * Real.exp (∑ i, n i / P.real (B i) * Q.real (B i) - ∑ i, n i) := by
        rw [Finset.prod_mul_distrib, ← Real.exp_sum, Finset.sum_sub_distrib]; rfl
    _ ≤ _ := mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (sub_le_sub_right (sum_gain hB hM) _))
        (Finset.prod_nonneg fun i _ => Real.rpow_nonneg measureReal_nonneg _)

/-- The same with logs, as the page has it, for a rival that gives every row a chance. -/
theorem log_ceiling (hB : ∀ i, MeasurableSet (B i)) (hn : ∀ i, 0 ≤ n i) [IsProbabilityMeasure P] (hP : ∀ i, 0 < P.real (B i)) {M : ℝ}
    (hM : ∀ x, gain B n P x ≤ M) (Q : Measure X) [IsProbabilityMeasure Q] (hQ : ∀ i, 0 < Q.real (B i)) :
    Real.log (setLik B n Q) - Real.log (setLik B n P) ≤ M - ∑ i, n i := by
  have h := Real.log_le_log (setLik_pos hQ) (ceiling hB hn hP hM Q)
  rw [Real.log_mul (setLik_pos hP).ne' (Real.exp_pos _).ne', Real.log_exp] at h
  linarith

/-- It is enough to look at the chosen points. -/
theorem gain_le_of_points (hn : ∀ i, 0 ≤ n i) {T : Finset X} (hT : ∀ x, ∃ y ∈ T, seen B x ⊆ seen B y) {M : ℝ}
    (hM : ∀ y ∈ T, gain B n P y ≤ M) (x : X) : gain B n P x ≤ M := by
  obtain ⟨y, hy, h⟩ := hT x
  refine le_trans (Finset.sum_le_sum fun i _ => ?_) (hM y hy)
  have p : 0 ≤ n i / P.real (B i) := div_nonneg (hn i) measureReal_nonneg
  by_cases hx : x ∈ B i
  · simp [hx, show y ∈ B i from h hx]
  · simp only [hx, ite_false]; split_ifs <;> [exact p; exact le_rfl]

/-- The largest `G` is never below `N`, so the ceiling is never below the fit. -/
theorem exists_gain_ge (hB : ∀ i, MeasurableSet (B i)) [IsProbabilityMeasure P] (hP : ∀ i, 0 < P.real (B i)) {M : ℝ}
    (hM : ∀ x, gain B n P x ≤ M) : ∑ i, n i ≤ M := by
  have h := sum_gain (Q := P) hB hM
  rwa [Finset.sum_congr rfl fun i _ => div_mul_cancel₀ (n i) (hP i).ne'] at h

open Filter Topology in
/-- **A fit is a best answer exactly if `G` is nowhere above `N`.** -/
theorem best_iff_gain (hB : ∀ i, MeasurableSet (B i)) (hn : ∀ i, 0 < n i) [hPp : IsProbabilityMeasure P] (hP : ∀ i, 0 < P.real (B i)) :
    SetBest B n P ↔ ∀ x, gain B n P x ≤ ∑ i, n i := by
  classical
  constructor
  · intro hb x
    by_contra hc
    rw [not_le] at hc
    -- the log-likelihood on the way to a point mass at `x`
    let f : ℝ → ℝ := fun t => ∑ i, n i * Real.log ((1 - t) * P.real (B i) + t * (Measure.dirac x).real (B i))
    have hd : HasDerivAt f (gain B n P x - ∑ i, n i) 0 := by
      have h1 : ∀ i, HasDerivAt (fun t => n i * Real.log ((1 - t) * P.real (B i) + t * (Measure.dirac x).real (B i)))
          (n i * (((Measure.dirac x).real (B i) - P.real (B i)) / P.real (B i))) 0 := fun i => by
        have a : HasDerivAt (fun t : ℝ => (1 - t) * P.real (B i) + t * (Measure.dirac x).real (B i))
            ((Measure.dirac x).real (B i) - P.real (B i)) 0 := by
          have := ((hasDerivAt_id (0 : ℝ)).mul_const ((Measure.dirac x).real (B i) - P.real (B i))).const_add (P.real (B i))
          rw [one_mul] at this
          exact this.congr_of_eventuallyEq (Eventually.of_forall fun t => by simp only [id]; ring)
        have := (a.log (by simpa using (hP i).ne')).const_mul (n i)
        simpa using this
      have := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => h1 i
      convert this using 1
      rw [gain, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      have := (hP i).ne'
      by_cases hx : x ∈ B i
      · simp only [hx, ite_true, measureReal_def, Measure.dirac_apply' _ (hB i), indicator_of_mem, Pi.one_apply, ENNReal.toReal_one]
        rw [← measureReal_def]; field_simp
      · simp only [hx, ite_false, measureReal_def, Measure.dirac_apply' _ (hB i), not_false_eq_true, indicator_of_notMem, ENNReal.toReal_zero]
        rw [← measureReal_def]; field_simp; ring
    have hup : ∀ᶠ t in 𝓝[>] (0 : ℝ), f 0 < f t := by
      have h2 := ((hasDerivAt_iff_tendsto_slope.1 hd).mono_left (nhdsWithin_mono (0 : ℝ) (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun t ht => ne_of_gt (mem_Ioi.1 ht)))).eventually_const_lt
        (sub_pos.2 hc)
      filter_upwards [h2, self_mem_nhdsWithin] with t ht ht0
      rw [slope_def_field, sub_zero, div_pos_iff_of_pos_right ht0] at ht
      linarith
    obtain ⟨t, h1, h2, h3⟩ := (hup.and (Ioo_mem_nhdsGT one_pos)).exists
    have hM : ∀ i, 0 < (mix t P (Measure.dirac x)).real (B i) := fun i => by
      rw [mix_real h2.le h3.le]
      exact add_pos_of_pos_of_nonneg (mul_pos (sub_pos.2 h3) (hP i)) (mul_nonneg h2.le measureReal_nonneg)
    have := hb.2 _ (isProb_mix (P := P) (Q := Measure.dirac x) h2.le h3.le)
    rw [← Real.log_le_log_iff (setLik_pos hM) (setLik_pos hP), log_setLik _ _ _ hM, log_setLik _ _ _ hP] at this
    refine this.not_gt ?_
    have e0 : f 0 = ∑ i, n i * Real.log (P.real (B i)) := by simp [f]
    rw [← e0]
    refine h1.trans_le (le_of_eq (Finset.sum_congr rfl fun i _ => ?_))
    rw [mix_real h2.le h3.le]
  · intro h
    refine ⟨hPp, fun Q hQ => ?_⟩
    simpa using ceiling hB (fun i => (hn i).le) hP h Q

/-! ## Theorem 5 -/

/-- **A best answer has no mass outside the page's chosen sets**: where the rows that hold a point are part of a larger `I(x)`, there is none. (For one lifetime: all
the mass lies in Turnbull's innermost intervals.) -/
theorem no_mass_outside (hB : ∀ i, MeasurableSet (B i)) (hn : ∀ i, 0 < n i) (hne : ∀ i, (B i).Nonempty) {T : Finset X} (hT : IsPoints B T)
    (hP : SetBest B n P) : P.real {x | ∀ y ∈ T, seen B x ≠ seen B y} = 0 := by
  classical
  have := hP.1
  have one : ∀ S : Set ι, (∀ y ∈ T, S ≠ seen B y) → P.real {x | seen B x = S} = 0 := by
    intro S hS
    by_contra hpos
    have hpos : 0 < P.real {x | seen B x = S} := lt_of_le_of_ne measureReal_nonneg (Ne.symm hpos)
    obtain ⟨x, hx⟩ : {x | seen B x = S}.Nonempty := by
      by_contra h; rw [not_nonempty_iff_eq_empty] at h; rw [h] at hpos; simp at hpos
    obtain ⟨y, hy, hxy⟩ := hT.covers x
    rw [mem_ofPred_eq] at hx
    rw [hx] at hxy
    obtain ⟨i, hi, hiS⟩ := not_subset.1 fun h => hS y hy (hxy.antisymm h)
    -- all the mass there is moved to `y`: the row `i` gains it, and no row loses any
    let f : X → X := fun z => if seen B z = S then y else z
    have hm : MeasurableSet {z | seen B z = S} := measurableSet_seen hB {S}
    have hf : Measurable f := Measurable.ite hm measurable_const measurable_id
    have hQ : IsProbabilityMeasure (P.map f) := inferInstance
    have e : ∀ j, (P.map f).real (B j) = P.real (f ⁻¹' B j) := fun j => map_measureReal_apply hf (hB j)
    have sub : ∀ j, B j ⊆ f ⁻¹' B j := fun j z hz => by
      by_cases h : seen B z = S
      · simp only [mem_preimage, f, h, ite_true]; exact hxy (h ▸ hz)
      · simpa only [mem_preimage, f, h, ite_false] using hz
    have hbest : SetBest B n (P.map f) := ⟨hQ, fun R hR => (hP.2 R hR).trans
      (setLik_mono (fun j => (hn j).le) fun j => (e j).symm ▸ measureReal_mono (sub j))⟩
    have h1 := same_chances hB hn hne hP hbest i
    have h2 : P.real (B i) + P.real {z | seen B z = S} ≤ P.real (f ⁻¹' B i) := by
      rw [← measureReal_union (disjoint_left.2 fun z hz (h : seen B z = S) => hiS (h ▸ hz)) hm]
      refine measureReal_mono (union_subset (sub i) fun z hz => ?_)
      simp only [mem_preimage, f, show seen B z = S from hz, ite_true]; exact hi
    rw [e i] at h1
    linarith
  have e : {x | ∀ y ∈ T, seen B x ≠ seen B y} = ⋃ S ∈ (Set.toFinite {S : Set ι | ∀ y ∈ T, S ≠ seen B y}).toFinset, {x | seen B x = S} := by
    ext x; simp
  rw [e]
  refine le_antisymm ((measureReal_biUnion_finset_le _ _).trans (le_of_eq (Finset.sum_eq_zero fun S hS => ?_))) measureReal_nonneg
  exact one S (by simpa using hS)

omit [MeasurableSpace X] [Fintype ι] in
/-- What the rows of one chosen point share is a set that they all hold: for one lifetime an interval, Turnbull's innermost one. -/
theorem innermost_eq {T : Finset X} (hT : IsPoints B T) {y : X} (hy : y ∈ T) : {x | seen B x = seen B y} = ⋂ i ∈ seen B y, B i := by
  ext x
  simp only [mem_ofPred_eq, mem_iInter]
  exact ⟨fun h i hi => (h ▸ hi : i ∈ seen B x), fun h => hT.largest y hy x fun i hi => h i hi⟩

open Classical in
omit [Fintype ι] in
/-- The heart of Theorem 5: on a line, numbers on the chosen points that add to 0 over all of them and over each row are all 0. -/
lemma zero_of_runs {B : ι → Set ℝ} (hO : ∀ i, (B i).OrdConnected) {T : Finset ℝ} (hT : IsPoints B T) {D : ℝ → ℝ} (h0 : ∑ y ∈ T, D y = 0)
    (h : ∀ i, (∑ y ∈ T with i ∈ seen B y, D y) = 0) : ∀ y ∈ T, D y = 0 := by
  by_contra hc
  push Not at hc
  have hne : (T.filter fun y => D y ≠ 0).Nonempty := by obtain ⟨y, hy, hd⟩ := hc; exact ⟨y, Finset.mem_filter.2 ⟨hy, hd⟩⟩
  -- the first point with a number that is not 0
  obtain ⟨y, hyT, hyD, hmin⟩ : ∃ y ∈ T, D y ≠ 0 ∧ ∀ w ∈ T, D w ≠ 0 → y ≤ w := by
    obtain ⟨hyT, hyD⟩ := Finset.mem_filter.1 (Finset.min'_mem _ hne)
    exact ⟨_, hyT, hyD, fun w hw hd => Finset.min'_le _ _ (Finset.mem_filter.2 ⟨hw, hd⟩)⟩
  have before : ∀ w ∈ T, w < y → D w = 0 := fun w hw hlt => by
    by_contra hd
    exact (hmin w hw hd).not_gt hlt
  by_cases hnext : (T.filter fun z => y < z).Nonempty
  · set z := (T.filter fun z => y < z).min' hnext with hz
    obtain ⟨hzT, hyz⟩ := Finset.mem_filter.1 (Finset.min'_mem _ hnext)
    -- a row that ends between the two
    obtain ⟨i, hi, hiz⟩ : ∃ i, i ∈ seen B y ∧ i ∉ seen B z := by
      refine not_subset.1 fun hs => hyz.ne (hT.distinct y hyT z hzT (hT.largest y hyT z hs).symm)
    refine hyD ?_
    refine (Finset.sum_eq_single_of_mem (f := D) y (Finset.mem_filter.2 ⟨hyT, hi⟩) ?_).symm.trans (h i)
    intro w hw hwy
    obtain ⟨hwT, hwB⟩ := Finset.mem_filter.1 hw
    rcases lt_or_gt_of_ne hwy with hlt | hgt
    · exact before w hwT hlt
    · exact absurd ((hO i).out hi hwB ⟨hyz.le, Finset.min'_le _ _ (Finset.mem_filter.2 ⟨hwT, hgt⟩)⟩) hiz
  · refine hyD ?_
    rw [← h0, Finset.sum_eq_single_of_mem y hyT]
    intro w hw hwy
    rcases lt_or_gt_of_ne hwy with hlt | hgt
    · exact before w hw hlt
    · exact absurd ⟨w, Finset.mem_filter.2 ⟨hw, hgt⟩⟩ hnext

/-- **Theorem 5.** One lifetime, no truncation: the rows are points and intervals of any kind. Each of Turnbull's innermost intervals has the same mass at every best
answer, whatever distribution that is. With `no_mass_outside` there is no other mass. -/
theorem turnbull_unique {B : ι → Set ℝ} {P Q : Measure ℝ} (hO : ∀ i, (B i).OrdConnected) (hn : ∀ i, 0 < n i) (hne : ∀ i, (B i).Nonempty)
    {T : Finset ℝ} (hT : IsPoints B T) (hP : SetBest B n P) (hQ : SetBest B n Q) :
    ∀ y ∈ T, P.real {x | seen B x = seen B y} = Q.real {x | seen B x = seen B y} := by
  classical
  have hB : ∀ i, MeasurableSet (B i) := fun i => (hO i).measurableSet
  have hm : ∀ y, MeasurableSet {x | seen B x = seen B y} := fun y => measurableSet_seen hB {seen B y}
  -- a set that the rows can tell is the sum of the innermost intervals in it
  have split : ∀ (R : Measure ℝ), SetBest B n R → ∀ U : Set (Set ι), R.real {x | seen B x ∈ U} =
      ∑ y ∈ T with seen B y ∈ U, R.real {x | seen B x = seen B y} := fun R hR U => by
    have := hR.1
    have hd : ((T.filter fun y => seen B y ∈ U : Finset ℝ) : Set ℝ).PairwiseDisjoint fun y => {x | seen B x = seen B y} := by
      intro y hy z hz hyz
      refine disjoint_left.2 fun x h1 h2 => hyz (hT.distinct y ?_ z ?_ (h1.symm.trans h2)) <;>
        simp_all
    rw [← measureReal_biUnion_finset hd fun y _ => hm y]
    refine le_antisymm ?_ (measureReal_mono fun x hx => ?_)
    · have h0 := no_mass_outside hB hn hne hT hR
      refine (measureReal_mono (s₂ := (⋃ y ∈ T.filter fun y => seen B y ∈ U, {x | seen B x = seen B y}) ∪ {x | ∀ y ∈ T, seen B x ≠ seen B y})
        fun x hx => ?_).trans ((measureReal_union_le _ _).trans (by rw [h0, add_zero]))
      by_cases h : ∀ y ∈ T, seen B x ≠ seen B y
      · exact Or.inr h
      · push Not at h
        obtain ⟨y, hy, e⟩ := h
        refine Or.inl (mem_iUnion₂.2 ⟨y, Finset.mem_filter.2 ⟨hy, ?_⟩, e⟩)
        rw [← e]; exact hx
    · obtain ⟨y, hy, e⟩ := mem_iUnion₂.1 hx
      rw [mem_ofPred_eq, show seen B x = seen B y from e]; exact (Finset.mem_filter.1 hy).2
  have key := zero_of_runs hO hT (D := fun y => P.real {x | seen B x = seen B y} - Q.real {x | seen B x = seen B y}) ?_ ?_
  · exact fun y hy => sub_eq_zero.1 (key y hy)
  · have a := split P hP univ
    have b := split Q hQ univ
    have := hP.1; have := hQ.1
    simp only [mem_univ, Finset.filter_true] at a b
    rw [Finset.sum_sub_distrib, ← a, ← b]; simp
  · intro i
    have a := split P hP {S | i ∈ S}
    have b := split Q hQ {S | i ∈ S}
    have c := same_chances hB hn hne hP hQ i
    have e : {x | seen B x ∈ {S : Set ι | i ∈ S}} = B i := by ext x; simp [seen]
    rw [e] at a b
    rw [Finset.sum_sub_distrib]
    exact sub_eq_zero.2 (a.symm.trans (c.trans b))

end Surpyval.NP

#print axioms Surpyval.NP.exists_points
#print axioms Surpyval.NP.masses_enough
#print axioms Surpyval.NP.exists_setBest
#print axioms Surpyval.NP.log_setLik_concave
#print axioms Surpyval.NP.no_lower_peak
#print axioms Surpyval.NP.same_chances
#print axioms Surpyval.NP.best_of_same_chances
#print axioms Surpyval.NP.ceiling
#print axioms Surpyval.NP.log_ceiling
#print axioms Surpyval.NP.gain_le_of_points
#print axioms Surpyval.NP.exists_gain_ge
#print axioms Surpyval.NP.best_iff_gain
#print axioms Surpyval.NP.no_mass_outside
#print axioms Surpyval.NP.innermost_eq
#print axioms Surpyval.NP.turnbull_unique
