import SurpyvalProofs.KaplanMeier

/-!
# What the Nelson-Aalen and Fleming-Harrington estimates are the answer to

**Theorems 33 to 36** of `docs/proofs/nonparametric.rst`, on the rows of `KaplanMeier.lean`: late entry, running units, counts or weights.

* `nelson_aalen_balance`: Theorem 33. It is the only cumulative hazard that moves at the failure ages alone and expects, up to every one of them, as many failures as were seen.
* `nelson_aalen_poisson`, `poisson_shares`: Theorem 34. Of all cumulative hazards it makes the Poisson form of the likelihood highest. There is always such a best one: no condition on the entries.
* `km_le_fh`, `fh_le_na`, `fh_eq_na`, `na_sub_km_le`: Theorem 35, the order of the three curves and how far apart they can be.
* `fleming_harrington_pulled_apart`: Theorem 36. Fleming and Harrington's step for tied ages is Nelson and Aalen's steps for the same ages pulled apart, in any order.
-/

open MeasureTheory Set

namespace Surpyval.NP

variable {ι : Type*} [Fintype ι] {D : ι → Watched}

lemma atRisk_pos (hD : ∀ i, (D i).Legal) {t : ℝ} (ht : t ∈ failTimes D) : 0 < atRisk D t :=
  (deaths_pos hD ht).trans_le (deaths_le_atRisk hD t)

/-! ## Theorem 33: balance -/

open Classical in
lemma expected_step (hD : ∀ i, (D i).Legal) (a : ℝ → ℝ) (t : ℝ) :
    expected D (stepHazard D a) t = ∑ s ∈ (failTimes D).filter (· ≤ t), atRisk D s * a s := by
  have row : ∀ i, stepHazard D a (min (D i).age t) - hazardAtEntry (stepHazard D a) (min (D i).entry (t : WithBot ℝ)) =
      ∑ s ∈ (failTimes D).filter (· ≤ t), if (D i).entry < (s : WithBot ℝ) ∧ s ≤ (D i).age then a s else 0 := fun i => by
    have h1 : stepHazard D a (min (D i).age t) = ∑ s ∈ (failTimes D).filter (· ≤ t), if s ≤ (D i).age then a s else 0 := by
      rw [stepHazard, ← Finset.sum_filter, Finset.filter_filter]
      congr 1; ext s; simp [and_comm]
    have h2 : hazardAtEntry (stepHazard D a) (min (D i).entry (t : WithBot ℝ)) =
        ∑ s ∈ (failTimes D).filter (· ≤ t), if (s : WithBot ℝ) ≤ (D i).entry then a s else 0 := by
      generalize (D i).entry = e
      induction e using WithBot.recBotCoe with
      | bot => simp [hazardAtEntry]
      | coe b =>
        have : min (b : WithBot ℝ) (t : WithBot ℝ) = ((min b t : ℝ) : WithBot ℝ) := (WithBot.coe_min b t).symm
        rw [this]
        change stepHazard D a (min b t) = _
        rw [stepHazard, ← Finset.sum_filter, Finset.filter_filter]
        congr 1; ext s; simp [and_comm]
    rw [h1, h2, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun s _ => ?_
    by_cases h : (s : WithBot ℝ) ≤ (D i).entry
    · have : s ≤ (D i).age := WithBot.coe_le_coe.1 (h.trans (hD i).entry_le)
      simp [h, this, h.not_gt]
    · simp [h, not_le.1 h]
  simp only [expected, row, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [atRisk, Finset.sum_mul]
  exact Finset.sum_congr rfl fun i _ => by split_ifs <;> ring

open Classical in
lemma seenBy_eq (D : ι → Watched) (t : ℝ) : seenBy D t = ∑ s ∈ (failTimes D).filter (· ≤ t), deaths D s := by
  simp only [seenBy, deaths]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases hf : (D i).failed = true
  · by_cases h : (D i).age ≤ t
    · rw [Finset.sum_eq_single_of_mem (D i).age (Finset.mem_filter.2 ⟨age_mem hf, h⟩)]
      · simp [hf, h]
      · intro s _ hs; simp [hs.symm]
    · rw [Finset.sum_eq_zero]
      · simp [h]
      · intro s hs
        have : (D i).age ≠ s := fun e => h (e ▸ (Finset.mem_filter.1 hs).2)
        simp [this]
  · simp [hf]

/-- Sums up to every point of a finite set agree exactly if the terms do. -/
lemma sums_eq_iff (T : Finset ℝ) (f g : ℝ → ℝ) :
    (∀ t ∈ T, ∑ s ∈ T.filter (· ≤ t), f s = ∑ s ∈ T.filter (· ≤ t), g s) ↔ ∀ t ∈ T, f t = g t := by
  constructor
  · intro h
    by_contra hc
    push Not at hc
    obtain ⟨u, hu, hne⟩ := hc
    have hs : (T.filter fun s => f s ≠ g s).Nonempty := ⟨u, Finset.mem_filter.2 ⟨hu, hne⟩⟩
    obtain ⟨t, ht, htn, hmin⟩ : ∃ t ∈ T, f t ≠ g t ∧ ∀ s ∈ T, f s ≠ g s → t ≤ s := by
      obtain ⟨a, b⟩ := Finset.mem_filter.1 (Finset.min'_mem _ hs)
      exact ⟨_, a, b, fun s hs' hd => Finset.min'_le _ _ (Finset.mem_filter.2 ⟨hs', hd⟩)⟩
    have e := h t ht
    rw [← sub_eq_zero, ← Finset.sum_sub_distrib] at e
    refine htn (sub_eq_zero.1 ((Finset.sum_eq_single_of_mem (s := T.filter fun s => s ≤ t) (f := fun s => f s - g s) t (Finset.mem_filter.2 ⟨ht, le_rfl⟩) ?_).symm.trans e))
    · intro s hs' hst
      obtain ⟨a, b⟩ := Finset.mem_filter.1 hs'
      by_contra hd
      exact hst (le_antisymm b (hmin s a fun e => hd (sub_eq_zero.2 e)))
  · exact fun h t _ => Finset.sum_congr rfl fun s hs => h s (Finset.mem_filter.1 hs).1

/-- **Theorem 33.** Of the cumulative hazards that move at the failure ages alone, that of Nelson and Aalen is the only one that expects, up to every failure age,
as many failures as were seen. -/
theorem nelson_aalen_balance (hD : ∀ i, (D i).Legal) (a : ℝ → ℝ) :
    (∀ t ∈ failTimes D, expected D (stepHazard D a) t = seenBy D t) ↔ ∀ t ∈ failTimes D, a t = deaths D t / atRisk D t := by
  simp only [expected_step hD, seenBy_eq]
  rw [sums_eq_iff]
  refine forall₂_congr fun t ht => ?_
  rw [eq_div_iff (atRisk_pos hD ht).ne', mul_comm]

/-! ## Theorem 34: the Poisson form of the likelihood -/

/-- `x ^ d exp (-r x)` is highest at `x = d / r`, and only there. -/
lemma one_time_poisson {d r x : ℝ} (hd : 0 < d) (hr : 0 < r) (hx : 0 ≤ x) :
    x ^ d * Real.exp (-(r * x)) ≤ (d / r) ^ d * Real.exp (-(r * (d / r))) ∧
      (x ≠ d / r → x ^ d * Real.exp (-(r * x)) < (d / r) ^ d * Real.exp (-(r * (d / r)))) := by
  suffices H : x ≠ d / r → x ^ d * Real.exp (-(r * x)) < (d / r) ^ d * Real.exp (-(r * (d / r))) by
    refine ⟨?_, H⟩
    rcases eq_or_ne x (d / r) with e | e
    · rw [e]
    · exact (H e).le
  intro hne
  have p0 : 0 < d / r := div_pos hd hr
  have pos : 0 < (d / r) ^ d * Real.exp (-(r * (d / r))) := by positivity
  rcases hx.eq_or_lt with e | hx
  · rw [← e, Real.zero_rpow hd.ne', zero_mul]; exact pos
  rw [← Real.log_lt_log_iff (by positivity) pos, Real.log_mul (by positivity) (Real.exp_pos _).ne', Real.log_mul (by positivity) (Real.exp_pos _).ne',
    Real.log_exp, Real.log_exp, Real.log_rpow hx, Real.log_rpow p0]
  have a := Real.log_lt_sub_one_of_pos (div_pos hx p0) (fun e => hne ((div_eq_one_iff_eq p0.ne').1 e))
  rw [Real.log_div hx.ne' p0.ne'] at a
  have e1 : d * (x / (d / r) - 1) = r * x - d := by field_simp
  have e2 : r * (d / r) = d := by field_simp
  rw [e2]
  nlinarith [mul_lt_mul_of_pos_left a hd]

/-- The product over the failure ages that the Poisson form comes to, for steps `a`. -/
noncomputable def poissonProd (D : ι → Watched) (a : ℝ → ℝ) : ℝ :=
  ∏ t ∈ failTimes D, a t ^ deaths D t * Real.exp (-(atRisk D t * a t))

open Classical in
/-- The steps between an entry and an age. -/
noncomputable def between (D : ι → Watched) (u : Watched) : Finset ℝ := (failTimes D).filter fun s : ℝ => u.entry < (s : WithBot ℝ) ∧ s ≤ u.age

open Classical in
lemma prod_poisson_rows (hD : ∀ i, (D i).Legal) {a : ℝ → ℝ} (h0 : ∀ t, 0 ≤ a t) :
    ∏ i, ((if (D i).failed then a (D i).age else 1) * Real.exp (-∑ s ∈ between D (D i), a s)) ^ (D i).n = poissonProd D a := by
  have n0 : ∀ i, 0 ≤ (D i).n := fun i => (hD i).n_pos.le
  have e1 : ∀ i, ((if (D i).failed then a (D i).age else 1) * Real.exp (-∑ s ∈ between D (D i), a s)) ^ (D i).n =
      (∏ t ∈ failTimes D, a t ^ (if (D i).failed = true ∧ (D i).age = t then (D i).n else 0)) *
        Real.exp (∑ t ∈ failTimes D, -((if (D i).entry < (t : WithBot ℝ) ∧ t ≤ (D i).age then (D i).n else 0) * a t)) := fun i => by
    rw [Real.mul_rpow (by split_ifs <;> [exact h0 _; exact zero_le_one]) (Real.exp_pos _).le, ← Real.exp_mul]
    congr 1
    · by_cases hf : (D i).failed = true
      · rw [Finset.prod_eq_single_of_mem (D i).age (age_mem hf)]
        · simp [hf]
        · intro s _ hs; simp [hs.symm]
      · simp [hf]
    · congr 1
      rw [between, Finset.sum_filter, neg_mul, Finset.sum_mul, Finset.sum_neg_distrib]
      congr 1
      exact Finset.sum_congr rfl fun t _ => by split_ifs <;> ring
  rw [Finset.prod_congr rfl fun i _ => e1 i, Finset.prod_mul_distrib, Finset.prod_comm, ← Real.exp_sum, Finset.sum_comm, Real.exp_sum,
    ← Finset.prod_mul_distrib, poissonProd]
  refine Finset.prod_congr rfl fun t _ => ?_
  congr 1
  · rw [deaths, Real.rpow_sum_of_nonneg (h0 t)]; intro i _; split_ifs <;> [exact n0 i; exact le_rfl]
  · rw [Finset.sum_neg_distrib, atRisk, Finset.sum_mul]

lemma atoms_le (H : Measure ℝ) [IsFiniteMeasure H] (u : Watched) : ∑ s ∈ between D u, H.real {s} ≤ H.real (after u.entry ∩ Iic u.age) := by
  classical
  have hd : ((between D u : Finset ℝ) : Set ℝ).PairwiseDisjoint fun s => ({s} : Set ℝ) := fun s _ t _ hst => by simpa using hst
  rw [← measureReal_biUnion_finset hd fun s _ => measurableSet_singleton s]
  refine measureReal_mono fun x hx => ?_
  obtain ⟨s, hs, e⟩ := mem_iUnion₂.1 hx
  rw [mem_singleton_iff.1 e]
  exact (Finset.mem_filter.1 hs).2

/-- The Poisson form for any cumulative hazard is at most the product of its steps at the failure ages. -/
lemma hazardLik_le (hD : ∀ i, (D i).Legal) (H : Measure ℝ) [IsFiniteMeasure H] : hazardLik D H ≤ poissonProd D fun t => H.real {t} := by
  rw [← prod_poisson_rows hD fun t => measureReal_nonneg]
  have n0 : ∀ i, (0 : ℝ) ≤ if (D i).failed then H.real {(D i).age} else 1 := fun i => by split_ifs <;> [exact measureReal_nonneg; exact zero_le_one]
  refine Finset.prod_le_prod₀ (fun i _ => Real.rpow_nonneg (mul_nonneg (n0 i) (Real.exp_pos _).le) _) fun i _ => ?_
  exact Real.rpow_le_rpow (mul_nonneg (n0 i) (Real.exp_pos _).le)
    (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (neg_le_neg (atoms_le H (D i)))) (n0 i)) (hD i).n_pos.le

lemma poissonProd_le (hD : ∀ i, (D i).Legal) {a : ℝ → ℝ} (h0 : ∀ t, 0 ≤ a t) : poissonProd D a ≤ poissonProd D fun t => deaths D t / atRisk D t :=
  Finset.prod_le_prod₀ (fun t _ => mul_nonneg (Real.rpow_nonneg (h0 t) _) (Real.exp_pos _).le) fun t ht =>
    (one_time_poisson (deaths_pos hD ht) (atRisk_pos hD ht) (h0 t)).1

instance : IsFiniteMeasure (nelsonAalenMeasure D) := by
  refine ⟨?_⟩
  rw [nelsonAalenMeasure, sum_apply]
  exact ENNReal.sum_lt_top.2 fun t _ => ENNReal.mul_lt_top ENNReal.ofReal_lt_top (measure_lt_top _ _)

open Classical in
lemma nelsonAalenMeasure_real (hD : ∀ i, (D i).Legal) {A : Set ℝ} (hA : MeasurableSet A) :
    (nelsonAalenMeasure D).real A = ∑ t ∈ failTimes D, if t ∈ A then deaths D t / atRisk D t else 0 := by
  rw [nelsonAalenMeasure, measureReal_def, sum_apply, ENNReal.toReal_sum]
  · refine Finset.sum_congr rfl fun t _ => ?_
    by_cases h : t ∈ A <;> simp [Measure.dirac_apply' _ hA, h, show 0 ≤ deaths D t / atRisk D t from kmShare_nonneg hD t]
  · exact fun t _ => ENNReal.mul_ne_top ENNReal.ofReal_ne_top (measure_ne_top _ _)

lemma measurableSet_after (e : WithBot ℝ) : MeasurableSet (after e) := by
  induction e using WithBot.recBotCoe with
  | bot => simp [after]
  | coe t => have : after (t : WithBot ℝ) = Ioi t := by ext y; simp [after]
             rw [this]; exact measurableSet_Ioi

lemma hazardLik_nelsonAalen (hD : ∀ i, (D i).Legal) : hazardLik D (nelsonAalenMeasure D) = poissonProd D fun t => deaths D t / atRisk D t := by
  classical
  rw [← prod_poisson_rows hD (a := fun t => deaths D t / atRisk D t) fun t => kmShare_nonneg hD t, hazardLik]
  refine Finset.prod_congr rfl fun i _ => ?_
  congr 2
  · by_cases hf : (D i).failed = true
    · simp only [hf, ite_true]
      rw [nelsonAalenMeasure_real hD (measurableSet_singleton _), Finset.sum_eq_single_of_mem (D i).age (age_mem hf)]
      · simp
      · intro s _ hs; simp [hs]
    · simp [hf]
  · rw [nelsonAalenMeasure_real hD ((measurableSet_after _).inter measurableSet_Iic), between, Finset.sum_filter]
    congr 1
    refine congrArg Neg.neg (Finset.sum_congr rfl fun s _ => ?_)
    · by_cases h : (D i).entry < (s : WithBot ℝ) ∧ s ≤ (D i).age
      · rw [ite_eq_left h, ite_eq_left (show s ∈ after (D i).entry ∩ Iic (D i).age from h)]
      · rw [ite_eq_right h, ite_eq_right (show s ∉ after (D i).entry ∩ Iic (D i).age from h)]

/-- **Theorem 34.** No cumulative hazard whatever makes the Poisson form of the likelihood higher than that of Nelson and Aalen. Nothing is asked of the entries. -/
theorem nelson_aalen_poisson (hD : ∀ i, (D i).Legal) (H : Measure ℝ) [IsFiniteMeasure H] : hazardLik D H ≤ hazardLik D (nelsonAalenMeasure D) := by
  rw [hazardLik_nelsonAalen hD]
  exact (hazardLik_le hD H).trans (poissonProd_le hD fun t => measureReal_nonneg)

/-- And one that is as high has the step `d / r` at every failure age. -/
theorem poisson_shares (hD : ∀ i, (D i).Legal) (H : Measure ℝ) [IsFiniteMeasure H] (h : hazardLik D (nelsonAalenMeasure D) ≤ hazardLik D H) :
    ∀ t ∈ failTimes D, H.real {t} = deaths D t / atRisk D t := by
  by_contra hc
  push Not at hc
  obtain ⟨t, ht, hne⟩ := hc
  rw [hazardLik_nelsonAalen hD] at h
  have hle := h.trans (hazardLik_le hD H)
  have pos : 0 < poissonProd D fun t => deaths D t / atRisk D t := Finset.prod_pos fun s hs =>
    mul_pos (Real.rpow_pos_of_pos (div_pos (deaths_pos hD hs) (atRisk_pos hD hs)) _) (Real.exp_pos _)
  refine (Finset.prod_lt_prod₀ (fun s hs => lt_of_le_of_ne (mul_nonneg (Real.rpow_nonneg measureReal_nonneg _) (Real.exp_pos _).le) fun e => ?_)
    (fun s hs => (one_time_poisson (deaths_pos hD hs) (atRisk_pos hD hs) measureReal_nonneg).1)
    ⟨t, ht, (one_time_poisson (deaths_pos hD ht) (atRisk_pos hD ht) measureReal_nonneg).2 hne⟩).not_ge hle
  exact (pos.trans_le hle).ne' (Finset.prod_eq_zero hs e.symm)

/-! ## Theorem 35: the order of the three curves -/

lemma harmonic_ge {r : ℝ} {d : ℕ} (hr : (d : ℝ) ≤ r) : (d : ℝ) / r ≤ ∑ l ∈ Finset.range d, 1 / (r - l) := by
  have h : ∀ l ∈ Finset.range d, 1 / r ≤ 1 / (r - l) := fun l hl => by
    have : (l : ℝ) < d := Nat.cast_lt.2 (Finset.mem_range.1 hl)
    exact one_div_le_one_div_of_le (by linarith) (by have : (0 : ℝ) ≤ l := Nat.cast_nonneg l; linarith)
  have := Finset.card_nsmul_le_sum _ _ _ h
  rw [Finset.card_range, nsmul_eq_mul] at this
  rwa [div_eq_mul_one_div]

/-- The Kaplan-Meier curve is nowhere above Fleming and Harrington's. -/
theorem km_le_fh (hD : ∀ i, (D i).Legal) {d : ℝ → ℕ} (hd : ∀ t ∈ failTimes D, deaths D t = d t) (t : ℝ) :
    kaplanMeier D t ≤ flemingHarrington D d t := by
  rw [show flemingHarrington D d t = _ from exp_curve _ t]
  refine Finset.prod_le_prod₀ (fun s _ => sub_nonneg.2 (kmShare_le_one hD s)) fun s hs => ?_
  have hs := (Finset.mem_filter.1 hs).1
  have p := deaths_pos hD hs
  have q := deaths_le_atRisk hD s
  rw [hd s hs] at p q
  have := (fh_share (Nat.cast_pos.1 p) q).le
  rw [sub_div, div_self (atRisk_pos hD hs).ne'] at this
  rw [kmShare, hd s hs]; linarith

/-- Fleming and Harrington's curve is nowhere above Nelson and Aalen's. -/
theorem fh_le_na (hD : ∀ i, (D i).Legal) {d : ℝ → ℕ} (hd : ∀ t ∈ failTimes D, deaths D t = d t) (t : ℝ) :
    flemingHarrington D d t ≤ nelsonAalen D t := by
  refine Real.exp_le_exp.2 (neg_le_neg (Finset.sum_le_sum fun s hs => ?_))
  have hs := (Finset.mem_filter.1 hs).1
  have q := deaths_le_atRisk hD s
  rw [hd s hs] at q ⊢
  exact harmonic_ge q

/-- Without ties the two are the same. -/
theorem fh_eq_na {d : ℝ → ℕ} (hd : ∀ t ∈ failTimes D, deaths D t = d t) (h1 : ∀ t ∈ failTimes D, d t = 1) (t : ℝ) :
    flemingHarrington D d t = nelsonAalen D t := by
  unfold flemingHarrington nelsonAalen
  congr 2
  refine Finset.sum_congr rfl fun s hs => ?_
  have hs := (Finset.mem_filter.1 hs).1
  rw [hd s hs, h1 s hs]; simp

lemma neg_log_le {x : ℝ} (h0 : 0 ≤ x) (h1 : x < 1) : -Real.log (1 - x) - x ≤ x ^ 2 / (2 * (1 - x)) := by
  have q : 0 < 1 - x := sub_pos.2 h1
  -- the difference is 0 at 0 and never falls
  let f : ℝ → ℝ := fun y => y ^ 2 / (2 * (1 - y)) + Real.log (1 - y) + y
  have hf : ∀ y ∈ Ico (0 : ℝ) 1, HasDerivAt f (y ^ 2 / (2 * (1 - y) ^ 2)) y := fun y hy => by
    have p : 1 - y ≠ 0 := (sub_pos.2 hy.2).ne'
    have a : HasDerivAt (fun y : ℝ => 1 - y) (-1) y := by simpa using (hasDerivAt_id y).const_sub 1
    have b := ((hasDerivAt_pow 2 y).div (a.const_mul 2) (mul_ne_zero two_ne_zero p)).add (a.log p) |>.add (hasDerivAt_id y)
    refine (b.congr_deriv ?_).congr_of_eventuallyEq (Filter.Eventually.of_forall fun z => by simp [f])
    simp only [Nat.cast_ofNat]; field_simp; ring
  have mono : MonotoneOn f (Ico 0 1) := monotoneOn_of_deriv_nonneg (convex_Ico 0 1)
    (fun y hy => (hf y hy).continuousAt.continuousWithinAt)
    (fun y hy => (hf y (interior_subset hy)).differentiableAt.differentiableWithinAt)
    fun y hy => by rw [(hf y (interior_subset hy)).deriv]; positivity
  have := mono ⟨le_rfl, one_pos⟩ ⟨h0, h1⟩ h0
  simp only [f] at this
  norm_num at this
  linarith

/-- **How far apart the curves can be**: up to an age `t` until which somebody was left after every failure age, Nelson and Aalen's curve is above Kaplan and Meier's by at most itself times
`∑ d ^ 2 / (2 r (r - d))`. -/
theorem na_sub_km_le (hD : ∀ i, (D i).Legal) {t : ℝ} (h : ∀ s ∈ failTimes D, s ≤ t → deaths D s < atRisk D s) :
    nelsonAalen D t - kaplanMeier D t ≤
      nelsonAalen D t * ∑ s ∈ (failTimes D).filter (· ≤ t), deaths D s ^ 2 / (2 * atRisk D s * (atRisk D s - deaths D s)) := by
  have key : ∀ s ∈ (failTimes D).filter (· ≤ t), 0 < 1 - kmShare D s ∧
      -(deaths D s ^ 2 / (2 * atRisk D s * (atRisk D s - deaths D s))) - deaths D s / atRisk D s ≤ Real.log (1 - kmShare D s) := fun s hs => by
    obtain ⟨hs, hst⟩ := Finset.mem_filter.1 hs
    have r0 := atRisk_pos hD hs
    have hlt := h s hs hst
    have x1 : kmShare D s < 1 := (div_lt_one r0).2 hlt
    refine ⟨sub_pos.2 x1, ?_⟩
    have := neg_log_le (kmShare_nonneg hD s) x1
    have e : kmShare D s ^ 2 / (2 * (1 - kmShare D s)) = deaths D s ^ 2 / (2 * atRisk D s * (atRisk D s - deaths D s)) := by
      have : atRisk D s - deaths D s ≠ 0 := (sub_pos.2 hlt).ne'
      have e1 : 1 - kmShare D s = (atRisk D s - deaths D s) / atRisk D s := by rw [kmShare]; field_simp
      rw [e1, kmShare]; field_simp
    rw [e] at this
    change _ - kmShare D s ≤ _
    linarith
  set G := ∑ s ∈ (failTimes D).filter (· ≤ t), deaths D s ^ 2 / (2 * atRisk D s * (atRisk D s - deaths D s)) with hG
  have hk : kaplanMeier D t = Real.exp (∑ s ∈ (failTimes D).filter (· ≤ t), Real.log (1 - kmShare D s)) := by
    rw [Real.exp_sum]
    exact Finset.prod_congr rfl fun s hs => (Real.exp_log (key s hs).1).symm
  have hle : nelsonAalen D t * Real.exp (-G) ≤ kaplanMeier D t := by
    rw [hk, nelsonAalen, ← Real.exp_add]
    refine Real.exp_le_exp.2 ?_
    have := Finset.sum_le_sum fun s hs => (key s hs).2
    rw [Finset.sum_sub_distrib, Finset.sum_neg_distrib] at this
    linarith
  have := Real.add_one_le_exp (-G)
  have p : 0 < nelsonAalen D t := Real.exp_pos _
  nlinarith [mul_le_mul_of_nonneg_left this p.le]

/-! ## Theorem 36: ties pulled apart -/

/-- `D'` is `D` with the tied failures pulled apart: failures of single units (a running unit can have any weight), the failures at ages that all differ, and otherwise nothing has changed its place. A failure keeps its place among the entries, the
last ages of the running units, and the failures at other ages. Of failures that were tied any may now come first. -/
structure PulledApart (D D' : ι → Watched) : Prop where
  one : ∀ i, (D i).failed = true → (D i).n = 1
  same_n : ∀ i, (D' i).n = (D i).n
  same_entry : ∀ i, (D' i).entry = (D i).entry
  same_failed : ∀ i, (D' i).failed = (D i).failed
  differ : ∀ i j, (D i).failed = true → (D j).failed = true → (D' i).age = (D' j).age → i = j
  entries : ∀ i j, (D i).failed = true → ((D j).entry < ((D' i).age : WithBot ℝ) ↔ (D j).entry < ((D i).age : WithBot ℝ))
  running : ∀ i j, (D i).failed = true → (D j).failed = false → ((D' i).age ≤ (D' j).age ↔ (D i).age ≤ (D j).age)
  others : ∀ i j, (D i).failed = true → (D j).failed = true → (D i).age < (D j).age → (D' i).age < (D' j).age

/-- **Theorem 36.** At each failure age `t` of `D`, the Nelson-Aalen steps of the ages pulled apart add to Fleming and Harrington's step `1 / r + 1 / (r - 1) + ... + 1 / (r - d + 1)`. -/
theorem fleming_harrington_pulled_apart {D' : ι → Watched} (hD : ∀ i, (D i).Legal) (h : PulledApart D D') {d : ℕ} {t : ℝ} (hd : deaths D t = d) :
    ∑ i with (D i).failed = true ∧ (D i).age = t, deaths D' (D' i).age / atRisk D' (D' i).age = ∑ l ∈ Finset.range d, 1 / (atRisk D t - l) := by
  classical
  let F : Finset ι := Finset.univ.filter fun i => (D i).failed = true ∧ (D i).age = t
  have hF : ∀ i, i ∈ F ↔ (D i).failed = true ∧ (D i).age = t := fun i => by simp [F]
  have hcard : F.card = d := by
    have : deaths D t = F.card := by
      rw [← Finset.sum_boole (fun i => (D i).failed = true ∧ (D i).age = t) Finset.univ, deaths]
      exact Finset.sum_congr rfl fun i _ => by by_cases hf : (D i).failed = true ∧ (D i).age = t <;> simp [hf, h.one i]
    exact_mod_cast this.symm.trans hd
  -- how many of the tied failures come before `i`
  let rk : ι → ℕ := fun i => (F.filter fun j => (D' j).age < (D' i).age).card
  have d1 : ∀ i ∈ F, deaths D' (D' i).age = 1 := fun i hi => by
    have hfi := ((hF i).1 hi).1
    rw [deaths, Finset.sum_eq_single_of_mem i (Finset.mem_univ _)]
    · simp [h.same_failed, hfi, h.same_n, h.one i hfi]
    · intro j _ hj
      rw [ite_eq_right]
      rintro ⟨a, b⟩
      rw [h.same_failed] at a
      exact hj (h.differ j i a hfi b)
  have r1 : ∀ i ∈ F, atRisk D' (D' i).age = atRisk D t - rk i := fun i hi => by
    obtain ⟨hfi, hai⟩ := (hF i).1 hi
    have e : (rk i : ℝ) = ∑ j, if (D j).failed = true ∧ (D j).age = t ∧ (D' j).age < (D' i).age then (1 : ℝ) else 0 := by
      rw [Finset.sum_boole]
      have : F.filter (fun j => (D' j).age < (D' i).age) =
          Finset.univ.filter fun j => (D j).failed = true ∧ (D j).age = t ∧ (D' j).age < (D' i).age := by ext j; simp [F, and_assoc]
      rw [← this]
    rw [e, atRisk, atRisk, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    have en := h.entries i j hfi
    rw [hai] at en
    simp only [h.same_n, h.same_entry, en]
    by_cases hej : (D j).entry < (t : WithBot ℝ)
    · by_cases hfj : (D j).failed = true
      · rcases lt_trichotomy (D j).age t with hlt | heq | hgt
        · have := h.others j i hfj hfi (hai ▸ hlt)
          simp [hej, hlt.not_ge, hlt.ne, this.not_ge]
        · by_cases hl : (D' j).age < (D' i).age
          · simp [hej, hfj, heq, hl, hl.not_ge, h.one j hfj]
          · simp [hej, hfj, heq, hl, not_lt.1 hl]
        · have := h.others i j hfi hfj (hai ▸ hgt)
          simp [hej, hgt.le, hgt.ne', this.le]
      · have := h.running i j hfi (by simpa using hfj)
        rw [hai] at this
        simp [hej, hfj, this]
    · have : ¬((D j).failed = true ∧ (D j).age = t ∧ (D' j).age < (D' i).age) := fun ⟨a, b, _⟩ => hej (b ▸ (hD j).entry_lt a)
      simp [hej, this]
  -- the places are 0, 1, ..., d - 1, each once
  have hlt : ∀ i ∈ F, rk i ∈ Finset.range d := fun i hi => by
    rw [Finset.mem_range, ← hcard]
    exact Finset.card_lt_card (Finset.filter_ssubset.2 ⟨i, hi, lt_irrefl _⟩)
  have hinj : ∀ i ∈ F, ∀ j ∈ F, rk i = rk j → i = j := by
    have mono : ∀ i ∈ F, ∀ j ∈ F, (D' i).age < (D' j).age → rk i < rk j := fun i hi j _ hij => by
      refine Finset.card_lt_card ⟨fun k hk => ?_, fun hs => ?_⟩
      · obtain ⟨a, b⟩ := Finset.mem_filter.1 hk; exact Finset.mem_filter.2 ⟨a, b.trans hij⟩
      · exact lt_irrefl _ (Finset.mem_filter.1 (hs (Finset.mem_filter.2 ⟨hi, hij⟩))).2
    intro i hi j hj e
    rcases lt_trichotomy (D' i).age (D' j).age with a | a | a
    · exact absurd e (mono i hi j hj a).ne
    · exact h.differ i j ((hF i).1 hi).1 ((hF j).1 hj).1 a
    · exact absurd e (mono j hj i hi a).ne'
  have hsurj : F.image rk = Finset.range d := by
    refine Finset.eq_of_subset_of_card_le (Finset.image_subset_iff.2 hlt) ?_
    rw [Finset.card_image_of_injOn fun i hi j hj => hinj i hi j hj, hcard, Finset.card_range]
  rw [← hsurj, Finset.sum_image hinj]
  exact Finset.sum_congr rfl fun i hi => by rw [d1 i hi, r1 i hi]

end Surpyval.NP

#print axioms Surpyval.NP.nelson_aalen_balance
#print axioms Surpyval.NP.nelson_aalen_poisson
#print axioms Surpyval.NP.poisson_shares
#print axioms Surpyval.NP.km_le_fh
#print axioms Surpyval.NP.fh_le_na
#print axioms Surpyval.NP.fh_eq_na
#print axioms Surpyval.NP.na_sub_km_le
#print axioms Surpyval.NP.fleming_harrington_pulled_apart
