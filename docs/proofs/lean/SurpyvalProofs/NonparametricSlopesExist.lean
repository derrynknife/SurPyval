import SurpyvalProofs.NonparametricSlopesRows

/-!
# When the best answers of a panel regression are a bounded set

**Theorem 22** of `docs/proofs/nonparametric.rst`, for the likelihood and the pseudo-likelihood.

* `slopes_bounded_iff`: the best answers are a bounded set that is not empty exactly when no direction puts every unit that had counted an event level with or ahead of all units inspected then or later.
* `slopes_ray_of_ahead`: with such a direction no best answer is alone: from each a whole ray is best.
* `slopes_none_of_behind`: there is none if a unit without an event is behind all that had one.
-/

set_option linter.unusedSectionVars false

open Set Filter Topology

namespace Surpyval.NonparametricSlopes

open NP

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι] {how : Bool} {U : ι → Inspected E} {β d : E} {L : ℝ → ℝ}

lemma counted_mono {u : Inspected E} {s t : ℝ} (h : u.Counted s) (hst : s ≤ t) : u.Counted t := by
  obtain ⟨r, hr, h1, h2⟩ := h
  exact ⟨r, hr, h1.trans hst, h2⟩

/-! ## With such a direction -/

open Classical in
/-- Minus the least `⟪d, z⟫` of the units that had counted an event by `t`; before the first event, minus the largest of all. -/
noncomputable def lag [Nonempty ι] (U : ι → Inspected E) (d : E) (t : ℝ) : ℝ :=
  if h : (Finset.univ.filter fun i => (U i).Counted t).Nonempty then -(Finset.univ.filter fun i => (U i).Counted t).inf' h fun i => inner ℝ d (U i).z
  else -Finset.univ.sup' Finset.univ_nonempty fun i => inner ℝ d (U i).z

lemma lag_mono [Nonempty ι] : Monotone (lag U d) := by
  classical
  intro s t hst
  unfold lag
  by_cases hs : (Finset.univ.filter fun i => (U i).Counted s).Nonempty
  · have hsub : (Finset.univ.filter fun i => (U i).Counted s) ⊆ Finset.univ.filter fun i => (U i).Counted t := fun i hi =>
      Finset.mem_filter.2 ⟨Finset.mem_univ i, counted_mono (Finset.mem_filter.1 hi).2 hst⟩
    rw [dite_eq_left hs, dite_eq_left (hs.mono hsub)]
    exact neg_le_neg (Finset.inf'_mono _ hsub hs)
  · rw [dite_eq_right hs]
    split_ifs with ht
    · obtain ⟨i, hi⟩ := ht
      exact neg_le_neg ((Finset.inf'_le _ hi).trans (Finset.le_sup' (fun i => inner ℝ d (U i).z) (Finset.mem_univ i)))
    · exact le_rfl

/-- At an inspection of a unit its mean does not rise. -/
lemma lag_add_le [Nonempty ι] (hd : Ahead U d) {j : ι} {t : ℝ} (ht : t ∈ (U j).visits) : lag U d t + inner ℝ d (U j).z ≤ 0 := by
  classical
  unfold lag
  split_ifs with h
  · have := Finset.le_inf' h (fun i => inner ℝ d (U i).z) fun i hi => hd.2 t ⟨j, ht⟩ i j (Finset.mem_filter.1 hi).2 ⟨t, ht, le_rfl⟩
    linarith
  · have := Finset.le_sup' (fun i => inner ℝ d (U i).z) (Finset.mem_univ j)
    linarith

/-- At an inspection by which the unit had counted an event its mean stays. -/
lemma lag_add_eq [Nonempty ι] (hd : Ahead U d) {j : ι} {t : ℝ} (ht : t ∈ (U j).visits) (hc : (U j).Counted t) : lag U d t + inner ℝ d (U j).z = 0 := by
  classical
  refine le_antisymm (lag_add_le hd ht) ?_
  have hj : j ∈ Finset.univ.filter fun i => (U i).Counted t := Finset.mem_filter.2 ⟨Finset.mem_univ j, hc⟩
  unfold lag
  rw [dite_eq_left ⟨j, hj⟩]
  have := Finset.inf'_le (fun i => inner ℝ d (U i).z) hj
  linarith

/-- The mean function that goes with coefficients moved by `s • d`. -/
noncomputable def moved [Nonempty ι] (U : ι → Inspected E) (d : E) (s : ℝ) (L : ℝ → ℝ) (t : ℝ) : ℝ := L t * Real.exp (s * lag U d t)

lemma isMean_moved [Nonempty ι] (hL : IsMean L) {s : ℝ} (hs : 0 ≤ s) : IsMean (moved U d s L) where
  zero := by rw [moved, hL.zero, zero_mul]
  mono := fun a ha b hb hab => mul_le_mul (hL.mono ha hb hab) (Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left (lag_mono hab) hs)) (Real.exp_pos _).le (mean_nonneg hL hb)
where
  mean_nonneg {L : ℝ → ℝ} (hL : IsMean L) {t : ℝ} (ht : t ∈ Ici (0 : ℝ)) : 0 ≤ L t := by
    rw [← hL.zero]; exact hL.mono (mem_Ici.2 le_rfl) ht ht

lemma mean_nonneg (hL : IsMean L) {t : ℝ} (ht : 0 ≤ t) : 0 ≤ L t := by
  rw [← hL.zero]; exact hL.mono (mem_Ici.2 le_rfl) ht ht

lemma moved_mean [Nonempty ι] (s : ℝ) (j : ι) (t : ℝ) :
    Real.exp (inner ℝ (β + s • d) (U j).z) * moved U d s L t = Real.exp (inner ℝ β (U j).z) * L t * Real.exp (s * (lag U d t + inner ℝ d (U j).z)) := by
  rw [moved, inner_add_left, inner_smul_left, mul_add, Real.exp_add, Real.exp_add]; simp only [RCLike.conj_to_real]; ring

lemma moved_ends [Nonempty ι] (hd : Ahead U d) (hL : IsMean L) {s : ℝ} (hs : 0 ≤ s) {j : ι} {t : ℝ} (ht : t ∈ (U j).visits) :
    Real.exp (inner ℝ (β + s • d) (U j).z) * moved U d s L t ≤ Real.exp (inner ℝ β (U j).z) * L t := by
  rw [moved_mean]
  exact mul_le_of_le_one_right (mul_nonneg (Real.exp_pos _).le (mean_nonneg hL ((U j).visits_pos t ht).le))
    (Real.exp_le_one_iff.2 (mul_nonpos_of_nonneg_of_nonpos hs (lag_add_le hd ht)))

lemma moved_gain [Nonempty ι] (hd : Ahead U d) (hL : IsMean L) {s : ℝ} (hs : 0 ≤ s) (r : Look U) (hr : hits how U r ≠ 0) :
    Real.exp (inner ℝ β (U r.1).z) * gain how U L r ≤ Real.exp (inner ℝ (β + s • d) (U r.1).z) * gain how U (moved U d s L) r := by
  have h1 : Real.exp (inner ℝ (β + s • d) (U r.1).z) * moved U d s L r.2 = Real.exp (inner ℝ β (U r.1).z) * L r.2 := by
    rw [moved_mean, lag_add_eq hd r.2.2 (counted_of_hit hr), mul_zero, Real.exp_zero, mul_one]
  rw [gain_eq, gain_eq, mul_sub, mul_sub, h1]
  refine sub_le_sub_left ?_ _
  have zero : Real.exp (inner ℝ (β + s • d) (U r.1).z) * moved U d s L 0 ≤ Real.exp (inner ℝ β (U r.1).z) * L 0 := by simp [moved, hL.zero]
  split_ifs
  · exact zero
  · rcases before_mem (U r.1) r.2 with h | h
    · rw [h]; exact zero
    · exact moved_ends hd hL hs h

lemma moved_lik [Nonempty ι] (hd : Ahead U d) (hL : IsMean L) {s : ℝ} (hs : 0 ≤ s) : slopeLik how U β L ≤ slopeLik how U (β + s • d) (moved U d s L) := by
  have hL' := isMean_moved (U := U) (d := d) hL hs
  obtain ⟨h1, h2⟩ := slopeLik_mono (how := how) (U := U) (β := β) (β' := β + s • d) hL hL' (fun i t ht => moved_ends hd hL hs (ends_sub _ ht)) (moved_gain hd hL hs)
  rw [slopeLik_eq hL.zero, slopeLik_eq hL'.zero]
  exact mul_le_mul (Real.exp_le_exp.2 (neg_le_neg h1)) h2 (reward_nonneg hL) (Real.exp_pos _).le

/-- **Theorem 22, second part**, of nonparametric.rst. With a direction `d` that puts every unit that had counted an event level with or ahead of all inspected then or later, no best answer is alone: from
each the coefficients can go on along `d` without an end, and all of these are best. -/
theorem slopes_ray_of_ahead (hd : Ahead U d) (h : SlopeBest how U β L) {s : ℝ} (hs : 0 ≤ s) : ∃ L', SlopeBest how U (β + s • d) L' := by
  rcases isEmpty_or_nonempty ι with _ | _
  · refine ⟨L, h.1, fun β' L' hL' => le_of_eq ?_⟩
    simp [slopeLik, panelLik]
  · exact ⟨_, isMean_moved h.1 hs, fun β' L' hL' => (h.2 β' L' hL').trans (moved_lik hd h.1 hs)⟩

/-- **Theorem 22, third part**. There is no best answer if besides a unit without an event by its last inspection, at `t`, is behind every unit that had counted one by `t`, and there are such units. -/
theorem slopes_none_of_behind (hd : Ahead U d) {i : ι} {t : ℝ} (ht : t ∈ (U i).visits) (hlast : ∀ s ∈ (U i).visits, s ≤ t)
    (hbehind : ∀ j, (U j).Counted t → inner ℝ d (U i).z < inner ℝ d (U j).z) (hsome : ∃ j, (U j).Counted t) : ¬ ∃ β L, SlopeBest how U β L := by
  classical
  rintro ⟨β, L, hL, hbest⟩
  haveI : Nonempty ι := ⟨i⟩
  have hpos : 0 < slopeLik how U β L := lik_id_pos.trans_le (hbest 0 _ isMean_id)
  have hLt : 0 < L t := by
    obtain ⟨j, hj⟩ := hsome
    obtain ⟨s, hst, hs⟩ := hit_of_counted (how := how) hj
    have h1 := (slopeLik_pos_iff hL).1 hpos ⟨j, s⟩ hs
    have s0 := (U j).visits_pos s s.2
    have h2 : 0 ≤ L (if how then 0 else (U j).before s) := mean_nonneg hL (by split_ifs; exacts [le_rfl, before_nonneg _ _])
    rw [gain_eq] at h1
    exact (by linarith : 0 < L s).trans_le (hL.mono (mem_Ici.2 s0.le) (mem_Ici.2 (s0.le.trans hst)) hst)
  have hlag : lag U d t + inner ℝ d (U i).z < 0 := by
    unfold lag
    have hne : (Finset.univ.filter fun i => (U i).Counted t).Nonempty := by
      obtain ⟨j, hj⟩ := hsome; exact ⟨j, Finset.mem_filter.2 ⟨Finset.mem_univ j, hj⟩⟩
    rw [dite_eq_left hne]
    have := (Finset.lt_inf'_iff hne (f := fun i => inner ℝ d (U i).z)).2 fun j hj => hbehind j (Finset.mem_filter.1 hj).2
    linarith
  have hL' := isMean_moved (U := U) (d := d) hL zero_le_one
  obtain ⟨-, h2⟩ := slopeLik_mono (how := how) (U := U) (β := β) (β' := β + (1 : ℝ) • d) hL hL' (fun i t ht => moved_ends hd hL zero_le_one (ends_sub _ ht))
    (moved_gain hd hL zero_le_one)
  have tend : t ∈ (U i).ends how := by
    have : t = (U i).visits.max' (U i).some_visit := le_antisymm (Finset.le_max' _ _ ht) (Finset.max'_le _ _ _ hlast)
    rw [this]; exact last_mem_ends _
  have h1 : cost how U (β + (1 : ℝ) • d) (moved U d 1 L) < cost how U β L := by
    refine Finset.sum_lt_sum (fun j _ => Finset.sum_le_sum fun s hs => moved_ends hd hL zero_le_one (ends_sub _ hs)) ⟨i, Finset.mem_univ i, ?_⟩
    refine Finset.sum_lt_sum (fun s hs => moved_ends hd hL zero_le_one (ends_sub _ hs)) ⟨t, tend, ?_⟩
    rw [moved_mean, one_mul]
    exact mul_lt_of_lt_one_right (mul_pos (Real.exp_pos _) hLt) (Real.exp_lt_one_iff.2 hlag)
  have hr : 0 < reward how U β L := by
    rw [slopeLik_eq hL.zero] at hpos
    exact pos_of_mul_pos_right hpos (Real.exp_pos _).le
  have := hbest (β + (1 : ℝ) • d) _ hL'
  rw [slopeLik_eq hL.zero, slopeLik_eq hL'.zero] at this
  have h3 : Real.exp (-cost how U β L) * reward how U β L < Real.exp (-cost how U (β + (1 : ℝ) • d) (moved U d 1 L)) * reward how U (β + (1 : ℝ) • d) (moved U d 1 L) :=
    mul_lt_mul (Real.exp_lt_exp.2 (neg_lt_neg h1)) h2 hr (Real.exp_pos _).le
  exact absurd this (not_le.2 h3)

/-! ## Without such a direction -/

/-- Some unit with an event is behind another one inspected then or later, by a share of the length of the coefficients. -/
lemma exists_behind [FiniteDimensional ℝ E] (hev : ∃ i t, (U i).Counted t) (h : ¬ ∃ d, Ahead U d) :
    ∃ δ > 0, ∀ β : E, ∃ i j t s, (U i).Counted t ∧ s ∈ (U j).visits ∧ t ≤ s ∧ δ * ‖β‖ ≤ inner ℝ β (U j).z - inner ℝ β (U i).z := by
  classical
  let P : Finset (ι × ι) := Finset.univ.filter fun p => ∃ t s, (U p.1).Counted t ∧ s ∈ (U p.2).visits ∧ t ≤ s
  have hP : P.Nonempty := by
    obtain ⟨i, t, r, hr, hrt, h0⟩ := hev
    exact ⟨(i, i), Finset.mem_filter.2 ⟨Finset.mem_univ _, r, r, ⟨r, hr, le_rfl, h0⟩, hr, le_rfl⟩⟩
  let f : E → ℝ := fun β => P.sup' hP fun p => inner ℝ β (U p.2).z - inner ℝ β (U p.1).z
  have hf : Continuous f := Continuous.finset_sup'_apply hP fun p _ => by fun_prop
  have get : ∀ β, ∃ i j t s, (U i).Counted t ∧ s ∈ (U j).visits ∧ t ≤ s ∧ f β ≤ inner ℝ β (U j).z - inner ℝ β (U i).z := fun β => by
    obtain ⟨p, hp, e⟩ := Finset.exists_mem_eq_sup' hP fun p : ι × ι => inner ℝ β (U p.2).z - inner ℝ β (U p.1).z
    obtain ⟨-, t, s, h1, h2, h3⟩ := Finset.mem_filter.1 hp
    exact ⟨p.1, p.2, t, s, h1, h2, h3, e.le⟩
  have hpos : ∀ d : E, d ≠ 0 → 0 < f d := fun d hd => by
    by_contra hc
    refine h ⟨d, hd, fun t _ i j hi ⟨s, hs, hts⟩ => ?_⟩
    have := Finset.le_sup' (fun p : ι × ι => inner ℝ d (U p.2).z - inner ℝ d (U p.1).z) (show (i, j) ∈ P from Finset.mem_filter.2 ⟨Finset.mem_univ _, t, s, hi, hs, hts⟩)
    have h2 : f d ≤ 0 := not_lt.1 hc
    have h3 : inner ℝ d (U j).z - inner ℝ d (U i).z ≤ f d := this
    linarith
  have h0 : ∀ β : E, β = 0 → ∀ δ : ℝ, δ * ‖β‖ ≤ f β := fun β e δ => by
    obtain ⟨p, hp⟩ := hP
    have := Finset.le_sup' (fun p : ι × ι => inner ℝ β (U p.2).z - inner ℝ β (U p.1).z) hp
    rw [e, norm_zero, mul_zero]
    simpa [e, f] using this
  obtain ⟨δ, hδ, hle⟩ : ∃ δ > 0, ∀ β ∈ Metric.sphere (0 : E) 1, δ ≤ f β := by
    rcases (Metric.sphere (0 : E) 1).eq_empty_or_nonempty with he | hne
    · exact ⟨1, one_pos, fun β hβ => absurd hβ (by rw [he]; exact notMem_empty β)⟩
    · obtain ⟨m, hm, hmin⟩ := (isCompact_sphere (0 : E) 1).exists_isMinOn hne hf.continuousOn
      exact ⟨f m, hpos m (fun e => by simp [e] at hm), fun β hβ => hmin hβ⟩
  refine ⟨δ, hδ, fun β => ?_⟩
  obtain ⟨i, j, t, s, h1, h2, h3, h4⟩ := get β
  refine ⟨i, j, t, s, h1, h2, h3, le_trans ?_ h4⟩
  by_cases hβ : β = 0
  · exact h0 β hβ δ
  · have hn : 0 < ‖β‖ := norm_pos_iff.2 hβ
    have h5 := hle (‖β‖⁻¹ • β) (by simp [norm_smul, hn.ne'])
    have h6 : f (‖β‖⁻¹ • β) = ‖β‖⁻¹ * f β := by
      have e : (fun p : ι × ι => inner ℝ (‖β‖⁻¹ • β) (U p.2).z - inner ℝ (‖β‖⁻¹ • β) (U p.1).z) =
          fun p : ι × ι => ‖β‖⁻¹ * (inner ℝ β (U p.2).z - inner ℝ β (U p.1).z) := by
        funext p; simp only [inner_smul_left, RCLike.conj_to_real]; ring
      simp only [f, e]
      exact (Finset.mul₀_sup' (inv_pos.2 hn).le _ _ hP).symm
    rw [h6] at h5
    calc δ * ‖β‖ ≤ ‖β‖⁻¹ * f β * ‖β‖ := mul_le_mul_of_nonneg_right h5 hn.le
      _ = f β := by field_simp

lemma mean_upper (k : ℕ) {c : ℝ} (hc : 0 < c) : ∃ M, ∀ x : ℝ, 0 ≤ x → c ≤ Real.exp (-x) * x ^ k / k.factorial → x ≤ M := by
  have h := (Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero k).eventually (gt_mem_nhds hc)
  obtain ⟨M, hM⟩ := eventually_atTop.1 h
  refine ⟨M, fun x hx hcx => ?_⟩
  by_contra hlt
  have h1 := hM x (not_le.1 hlt).le
  have h2 : Real.exp (-x) * x ^ k / k.factorial ≤ x ^ k * Real.exp (-x) := by
    rw [mul_comm]
    exact div_le_self (mul_nonneg (pow_nonneg hx k) (Real.exp_pos _).le) (by exact_mod_cast Nat.factorial_pos k)
  linarith

lemma mean_lower {k : ℕ} (hk : k ≠ 0) {c x : ℝ} (hx : 0 ≤ x) (hcx : c ≤ Real.exp (-x) * x ^ k / k.factorial) : min 1 c ≤ x := by
  rcases le_or_gt 1 x with h | h
  · exact (min_le_left _ _).trans h
  · refine (min_le_right _ _).trans (hcx.trans ?_)
    calc Real.exp (-x) * x ^ k / k.factorial ≤ Real.exp (-x) * x ^ k :=
          div_le_self (mul_nonneg (Real.exp_pos _).le (pow_nonneg hx k)) (by exact_mod_cast Nat.factorial_pos k)
      _ ≤ 1 * x ^ k := mul_le_mul_of_nonneg_right (Real.exp_le_one_iff.2 (neg_nonpos.2 hx)) (pow_nonneg hx k)
      _ ≤ x := by rw [one_mul]; exact pow_le_of_le_one hx h.le hk

lemma lik_le_term (hL : IsMean L) (r : Look U) : slopeLik how U β L ≤
    Real.exp (-(Real.exp (inner ℝ β (U r.1).z) * gain how U L r)) * (Real.exp (inner ℝ β (U r.1).z) * gain how U L r) ^ hits how U r / (hits how U r).factorial :=
  slopeLik_le_row hL r

attribute [local irreducible] slopeLik in
/-- Where the likelihood is `c` or more, no unit has a large mean. -/
lemma means_bounded (how : Bool) (U : ι → Inspected E) {c : ℝ} (hc : 0 < c) : ∃ M, 0 < M ∧ ∀ (β : E) (L : ℝ → ℝ), IsMean L → c ≤ slopeLik how U β L →
    ∀ j, ∀ s ∈ (U j).visits, Real.exp (inner ℝ β (U j).z) * L s ≤ M := by
  have hex : ∀ r : Look U, ∃ M, ∀ x : ℝ, 0 ≤ x → c ≤ Real.exp (-x) * x ^ hits how U r / (hits how U r).factorial → x ≤ M := fun r => mean_upper _ hc
  choose M hM using hex
  refine ⟨(∑ r, |M r|) + 1, add_pos_of_nonneg_of_pos (Finset.sum_nonneg fun _ _ => abs_nonneg _) one_pos, fun β L hL hlik j s hs => ?_⟩
  set w := Real.exp (inner ℝ β (U j).z) with hw
  have w0 : 0 < w := Real.exp_pos _
  have h1 : ∀ r : Look U, Real.exp (inner ℝ β (U r.1).z) * gain how U L r ≤ |M r| := fun r =>
    (hM r _ (mul_nonneg (Real.exp_pos _).le (gain_nonneg hL r)) (hlik.trans (lik_le_term hL r))).trans (le_abs_self _)
  have hlast : L s ≤ ∑ t ∈ (U j).ends how, L t := by
    refine (hL.mono (mem_Ici.2 ((U j).visits_pos s hs).le) (mem_Ici.2 ((U j).visits_pos _ (Finset.max'_mem _ _)).le) (Finset.le_max' _ _ hs)).trans ?_
    exact Finset.single_le_sum (f := L) (fun t ht => mean_nonneg hL (ends_pos (U j) ht).le) (last_mem_ends (how := how) (U j))
  have h2 : w * L s ≤ ∑ t : {t // t ∈ (U j).visits}, w * gain how U L ⟨j, t⟩ := by
    rw [← Finset.mul_sum, sum_gain hL.zero]
    exact mul_le_mul_of_nonneg_left hlast w0.le
  have h3 : ∑ t : {t // t ∈ (U j).visits}, w * gain how U L ⟨j, t⟩ ≤ ∑ t : {t // t ∈ (U j).visits}, |M ⟨j, t⟩| := Finset.sum_le_sum fun t _ => h1 ⟨j, t⟩
  have h4 : ∑ t : {t // t ∈ (U j).visits}, |M ⟨j, t⟩| ≤ ∑ r, |M r| := by
    rw [Fintype.sum_sigma]
    exact Finset.single_le_sum (f := fun i => ∑ t : {t // t ∈ (U i).visits}, |M ⟨i, t⟩|) (fun i _ => Finset.sum_nonneg fun _ _ => abs_nonneg _) (Finset.mem_univ j)
  linarith

attribute [local irreducible] slopeLik in
/-- Where the likelihood is `c` or more, the coefficients and the mean function are bounded. -/
lemma answers_bounded [FiniteDimensional ℝ E] (hev : ∃ i t, (U i).Counted t) (h : ¬ ∃ d, Ahead U d) {c : ℝ} (hc : 0 < c) :
    ∃ R, ∀ (β : E) (L : ℝ → ℝ), IsMean L → c ≤ slopeLik how U β L → ‖β‖ ≤ R ∧ ∀ j, ∀ s ∈ (U j).visits, L s ≤ R := by
  classical
  obtain ⟨δ, hδ, hb⟩ := exists_behind hev h
  obtain ⟨M, hM0, hM⟩ := means_bounded how U hc
  have m0 : 0 < min 1 c := lt_min one_pos hc
  set R := Real.log (M / min 1 c) / δ with hR
  have hβ : ∀ (β : E) (L : ℝ → ℝ), IsMean L → c ≤ slopeLik how U β L → ‖β‖ ≤ R := fun β L hL hlik => by
    obtain ⟨i, j, t, s, hi, hs, hts, hle⟩ := hb β
    obtain ⟨u, hut, hu⟩ := hit_of_counted (how := how) hi
    have u0 := (U i).visits_pos u u.2
    have h1 : min 1 c ≤ Real.exp (inner ℝ β (U i).z) * gain how U L ⟨i, u⟩ :=
      mean_lower hu (mul_nonneg (Real.exp_pos _).le (gain_nonneg hL _)) (hlik.trans (lik_le_term hL ⟨i, u⟩))
    have h2 : gain how U L ⟨i, u⟩ ≤ L s := by
      have h3 : 0 ≤ L (if how then 0 else (U i).before u) := mean_nonneg hL (by split_ifs; exacts [le_rfl, before_nonneg _ _])
      have h4 : L u ≤ L s := hL.mono (mem_Ici.2 u0.le) (mem_Ici.2 (u0.le.trans (hut.trans hts))) (hut.trans hts)
      rw [gain_eq]; dsimp only; linarith
    have h5 := hM β L hL hlik j s hs
    have h6 : min 1 c ≤ Real.exp (inner ℝ β (U i).z) * L s := h1.trans (mul_le_mul_of_nonneg_left h2 (Real.exp_pos _).le)
    have h7 : Real.exp (inner ℝ β (U j).z - inner ℝ β (U i).z) ≤ M / min 1 c := by
      rw [Real.exp_sub, div_le_div_iff₀ (Real.exp_pos _) m0]
      calc Real.exp (inner ℝ β (U j).z) * min 1 c ≤ Real.exp (inner ℝ β (U j).z) * (Real.exp (inner ℝ β (U i).z) * L s) := mul_le_mul_of_nonneg_left h6 (Real.exp_pos _).le
        _ = Real.exp (inner ℝ β (U j).z) * L s * Real.exp (inner ℝ β (U i).z) := by ring
        _ ≤ M * Real.exp (inner ℝ β (U i).z) := mul_le_mul_of_nonneg_right h5 (Real.exp_pos _).le
    rw [hR, le_div_iff₀ hδ, mul_comm]
    exact hle.trans ((Real.le_log_iff_exp_le (div_pos hM0 m0)).2 h7)
  refine ⟨max R (M * Real.exp (R * ∑ j, ‖(U j).z‖)), fun β L hL hlik => ⟨(hβ β L hL hlik).trans (le_max_left _ _), fun j s hs => le_trans ?_ (le_max_right _ _)⟩⟩
  have h1 := hM β L hL hlik j s hs
  have h2 : -inner ℝ β (U j).z ≤ R * ∑ j, ‖(U j).z‖ := by
    have hz : ‖(U j).z‖ ≤ ∑ j, ‖(U j).z‖ := Finset.single_le_sum (f := fun j => ‖(U j).z‖) (fun _ _ => norm_nonneg _) (Finset.mem_univ j)
    calc -inner ℝ β (U j).z ≤ |inner ℝ β (U j).z| := neg_le_abs _
      _ ≤ ‖β‖ * ‖(U j).z‖ := abs_real_inner_le_norm _ _
      _ ≤ R * ∑ j, ‖(U j).z‖ := mul_le_mul (hβ β L hL hlik) hz (norm_nonneg _) ((norm_nonneg _).trans (hβ β L hL hlik))
  calc L s = Real.exp (inner ℝ β (U j).z) * L s * Real.exp (-inner ℝ β (U j).z) := by
        rw [mul_right_comm, ← Real.exp_add, add_neg_cancel, Real.exp_zero, one_mul]
    _ ≤ M * Real.exp (R * ∑ j, ‖(U j).z‖) := mul_le_mul h1 (Real.exp_le_exp.2 h2) (Real.exp_pos _).le hM0.le

/-! ### The highest value is reached -/

open Classical in
/-- All inspection times. -/
noncomputable def allVisits (U : ι → Inspected E) : Finset ℝ := Finset.univ.biUnion fun i => (U i).visits

lemma mem_allVisits {i : ι} {t : ℝ} (h : t ∈ (U i).visits) : t ∈ allVisits U := by
  classical
  exact Finset.mem_biUnion.2 ⟨i, Finset.mem_univ i, h⟩

lemma allVisits_pos {t : ℝ} (h : t ∈ allVisits U) : 0 < t := by
  classical
  obtain ⟨i, -, hi⟩ := Finset.mem_biUnion.1 h
  exact (U i).visits_pos t hi

/-- The mean function with the steps `δ`. -/
noncomputable def ofSteps (T : Finset ℝ) (δ : T → ℝ) (t : ℝ) : ℝ := ∑ e : T, if (e : ℝ) ≤ t then δ e else 0

lemma isMean_ofSteps {T : Finset ℝ} (hT : ∀ e ∈ T, 0 < e) {δ : T → ℝ} (h : ∀ e, 0 ≤ δ e) : IsMean (ofSteps T δ) where
  zero := Finset.sum_eq_zero fun e _ => ite_eq_right (not_le.2 (hT e e.2))
  mono := fun a _ b _ hab => Finset.sum_le_sum fun e _ => by
    by_cases he : (e : ℝ) ≤ a
    · rw [ite_eq_left he, ite_eq_left (he.trans hab)]
    · rw [ite_eq_right he]; split_ifs; exacts [h e, le_rfl]

lemma slopeLik_congr {L' : ℝ → ℝ} (h0 : L 0 = L' 0) (h : ∀ i, ∀ t ∈ (U i).visits, L t = L' t) : slopeLik how U β L = slopeLik how U β L' := by
  refine Finset.prod_congr rfl fun r _ => ?_
  have e : (rowOf how U β r).rise L = (rowOf how U β r).rise L' := by
    rw [rise_eq, rise_eq, gain_eq, gain_eq, h _ _ r.2.2]
    congr 1
    split_ifs
    · exact h0
    · rcases before_mem (U r.1) r.2 with e | e
      · rw [e, h0]
      · exact h _ _ e
  rw [Count.chance, Count.chance, e]

lemma continuous_slopeLik (T : Finset ℝ) : Continuous fun p : E × (T → ℝ) => slopeLik how U p.1 (ofSteps T p.2) := by
  refine continuous_finsetProd _ fun r _ => ?_
  have h1 : ∀ t, Continuous fun p : E × (T → ℝ) => ofSteps T p.2 t := fun t =>
    continuous_finsetSum _ fun e _ => by split_ifs; exacts [(continuous_apply e).comp continuous_snd, continuous_const]
  have h2 : Continuous fun p : E × (T → ℝ) => Real.exp (inner ℝ p.1 (U r.1).z) := by fun_prop
  have h3 : Continuous fun p : E × (T → ℝ) => ofSteps T p.2 r.2 - ofSteps T p.2 (if how then 0 else (U r.1).before r.2) := (h1 _).sub (h1 _)
  have h4 := h2.mul h3
  exact ((Real.continuous_exp.comp h4.neg).mul (h4.pow (hits how U r))).div_const ((hits how U r).factorial : ℝ)

lemma exists_ofSteps (hL : IsMean L) : ∃ δ : allVisits U → ℝ, (∀ e, 0 ≤ δ e ∧ δ e ≤ L e) ∧ ∀ i, ∀ t ∈ (U i).visits, L t = ofSteps (allVisits U) δ t := by
  classical
  obtain ⟨δ, h0, h⟩ := exists_steps (insert 0 (allVisits U)) (fun s hs => (Finset.mem_insert.1 hs).elim (fun e => e.ge) fun hs => (allVisits_pos hs).le) hL
  have key : ∀ t ∈ allVisits U, L t = ofSteps (allVisits U) (fun e => δ e) t := fun t ht => by
    have h1 := h 0 (Finset.mem_insert_self _ _) t (Finset.mem_insert_of_mem ht) (allVisits_pos ht).le
    rw [hL.zero, sub_zero] at h1
    rw [h1, ofSteps, Finset.sum_coe_sort (allVisits U) fun e => if e ≤ t then δ e else 0, ← Finset.sum_filter]
    refine Finset.sum_congr ?_ fun _ _ => rfl
    ext e
    simp only [Finset.mem_filter, Finset.mem_insert]
    exact ⟨fun ⟨a, b, c⟩ => ⟨a.resolve_left b.ne', c⟩, fun ⟨a, c⟩ => ⟨.inr a, allVisits_pos a, c⟩⟩
  refine ⟨fun e => δ e, fun e => ⟨h0 e, ?_⟩, fun i t ht => key t (mem_allVisits ht)⟩
  rw [key e e.2]
  have := Finset.single_le_sum (f := fun a : allVisits U => if (a : ℝ) ≤ e then δ a else 0) (fun a _ => by split_ifs; exacts [h0 a, le_rfl]) (Finset.mem_univ e)
  simpa [ofSteps] using this

attribute [local irreducible] slopeLik in
lemma exists_slopeBest [FiniteDimensional ℝ E] (hev : ∃ i t, (U i).Counted t) (h : ¬ ∃ d, Ahead U d) : ∃ β L, SlopeBest how U β L := by
  classical
  have hc : 0 < slopeLik how U 0 fun t => t := lik_id_pos
  obtain ⟨R, hR⟩ := answers_bounded (how := how) hev h hc
  set T := allVisits U
  let K : Set (E × (T → ℝ)) := Metric.closedBall 0 R ×ˢ Set.pi univ fun _ => Icc 0 R
  have hK : IsCompact K := (isCompact_closedBall _ _).prod (isCompact_univ_pi fun _ => isCompact_Icc)
  have into : ∀ β L, IsMean L → (slopeLik how U 0 fun t => t) ≤ slopeLik how U β L → ∃ δ, (β, δ) ∈ K ∧ slopeLik how U β (ofSteps T δ) = slopeLik how U β L := fun β L hL hlik => by
    obtain ⟨h1, h2⟩ := hR β L hL hlik
    obtain ⟨δ, h3, h4⟩ := exists_ofSteps (U := U) hL
    refine ⟨δ, ⟨mem_closedBall_zero_iff.2 h1, fun e _ => ⟨(h3 e).1, (h3 e).2.trans ?_⟩⟩, slopeLik_congr ?_ fun i t ht => (h4 i t ht).symm⟩
    · obtain ⟨i, -, hi⟩ := Finset.mem_biUnion.1 e.2
      exact h2 i e hi
    · rw [(isMean_ofSteps (fun e he => allVisits_pos he) fun e => (h3 e).1).zero, hL.zero]
  obtain ⟨δ0, hδ0, e0⟩ := into 0 _ isMean_id le_rfl
  obtain ⟨⟨β, δ⟩, hm, hmax⟩ := hK.exists_isMaxOn ⟨_, hδ0⟩ (continuous_slopeLik (how := how) (U := U) T).continuousOn
  have hstart : (slopeLik how U 0 fun t => t) ≤ slopeLik how U β (ofSteps T δ) := e0 ▸ hmax hδ0
  refine ⟨β, ofSteps T δ, isMean_ofSteps (fun e he => allVisits_pos he) fun e => (hm.2 e (mem_univ e)).1, fun β' L' hL' => ?_⟩
  rcases le_total (slopeLik how U β' L') (slopeLik how U 0 fun t => t) with h1 | h1
  · exact h1.trans hstart
  · obtain ⟨δ', h2, h3⟩ := into β' L' hL' h1
    rw [← h3]; exact hmax h2

/-- **Theorem 22** of nonparametric.rst. Some unit counted an event. The best answers are a bounded set that is not empty exactly when there is no direction `d` other than 0 such that at every inspection
time each unit that had counted an event by then has `⟪d, z⟫` at least as high as every unit inspected then or later. -/
theorem slopes_bounded_iff [FiniteDimensional ℝ E] (hev : ∃ i t, (U i).Counted t) : ((∃ β L, SlopeBest how U β L) ∧ BoundedBest how U) ↔ ¬ ∃ d, Ahead U d := by
  constructor
  · rintro ⟨⟨β, L, hb⟩, R, hR⟩ ⟨d, hd⟩
    have hn : 0 < ‖d‖ := norm_pos_iff.2 hd.1
    have hs : 0 ≤ (|R| + ‖β‖ + 1) / ‖d‖ := by positivity
    obtain ⟨L', hL'⟩ := slopes_ray_of_ahead hd hb hs
    have h1 := (hR _ _ hL').1
    have h2 : ‖((|R| + ‖β‖ + 1) / ‖d‖) • d‖ = |R| + ‖β‖ + 1 := by rw [norm_smul, Real.norm_of_nonneg hs, div_mul_cancel₀ _ hn.ne']
    have h3 := norm_sub_le (β + ((|R| + ‖β‖ + 1) / ‖d‖) • d) β
    rw [add_sub_cancel_left, h2] at h3
    linarith [le_abs_self R]
  · intro h
    refine ⟨exists_slopeBest hev h, ?_⟩
    obtain ⟨R, hR⟩ := answers_bounded (how := how) hev h (lik_id_pos (how := how) (U := U) (β := 0))
    exact ⟨R, fun β L hb => hR β L hb.1 (hb.2 0 _ isMean_id)⟩

end Surpyval.NonparametricSlopes

#print axioms Surpyval.NonparametricSlopes.slopes_bounded_iff
#print axioms Surpyval.NonparametricSlopes.slopes_ray_of_ahead
#print axioms Surpyval.NonparametricSlopes.slopes_none_of_behind
