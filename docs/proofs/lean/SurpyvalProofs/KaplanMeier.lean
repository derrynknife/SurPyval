import SurpyvalProofs.NonparametricData

/-!
# The Kaplan-Meier estimate is the best of all distributions

**Theorem 6** of `docs/proofs/nonparametric.rst`, whole: failures at known ages and units still running, watched from the start or from an
entry of their own, with counts or weights, and any probability measure as a rival.

* `kaplan_meier_iff`: there is a best answer exactly if the Kaplan-Meier estimate is above 0 at every entry; `kaplan_meier_iff_plain` says the same in plain words.
* `kaplan_meier_best`: then every distribution with that curve is one; `exists_kaplan_meier`: there is such a distribution.
* `best_shares`: at every best answer the share that fails at each failure age is the Kaplan-Meier share.
* `lik_lt_of_no_best`, `lik_near`: if there is none, the product of the shares is still the least upper bound.
* `nelson_aalen_not_best`, `fleming_harrington_not_best`: with a failure these two curves are not best.
-/

open MeasureTheory Set

namespace Surpyval.NP

variable {ι : Type*} [Fintype ι] {D : ι → Watched} {P : Measure ℝ}

lemma measurableSet_after (e : WithBot ℝ) : MeasurableSet (after e) := by
  induction e using WithBot.recBotCoe with
  | bot => simp [after]
  | coe t => have : after (t : WithBot ℝ) = Ioi t := by ext y; simp [after]
             rw [this]; exact measurableSet_Ioi

/-! ## From a distribution to its shares -/

lemma share_nonneg (P : Measure ℝ) (t : ℝ) : 0 ≤ share P t := by unfold share; positivity

lemma share_le_one (P : Measure ℝ) [IsFiniteMeasure P] (t : ℝ) : share P t ≤ 1 :=
  div_le_one_of_le₀ (measureReal_mono (by simp)) measureReal_nonneg

lemma share_mul (P : Measure ℝ) [IsFiniteMeasure P] (t : ℝ) :
    share P t * P.real (Ici t) = P.real {t} := by
  rcases eq_or_ne (P.real (Ici t)) 0 with h | h
  · have : P.real {t} ≤ P.real (Ici t) := measureReal_mono (by simp)
    rw [h, mul_zero]; exact le_antisymm measureReal_nonneg (h ▸ this)
  · exact div_mul_cancel₀ _ h

lemma ioi_eq (P : Measure ℝ) [IsFiniteMeasure P] (t : ℝ) :
    P.real (Ioi t) = P.real (Ici t) * (1 - share P t) := by
  have h : P.real (Ici t) = P.real {t} + P.real (Ioi t) := by
    rw [← measureReal_union (by simp) measurableSet_Ioi]
    congr 1; ext y; simp [le_iff_eq_or_lt]
  have := share_mul P t
  nlinarith

/-- **The heart of Theorem 6.** What lies in `B`, past every age of `S`, is at most what lies in `A` times the shares left at each age of `S`:
whatever else the distribution does in between can only take from it. -/
lemma left_le (P : Measure ℝ) [IsFiniteMeasure P] (S : Finset ℝ) {A : Set ℝ} (hS : ∀ s ∈ S, Ici s ⊆ A) :
    ∀ B : Set ℝ, B ⊆ A → (∀ s ∈ S, B ⊆ Ioi s) → P.real B ≤ P.real A * ∏ s ∈ S, (1 - share P s) := by
  induction S using Finset.induction_on_max with
  | empty => intro B hB _; simpa using measureReal_mono hB
  | insert a S hlt ih =>
    intro B _ hB
    have ha : a ∉ S := fun h => (hlt a h).false
    rw [Finset.prod_insert ha]
    have h1 := ih (fun s hs => hS s (Finset.mem_insert_of_mem hs)) (Ici a) (hS a (Finset.mem_insert_self _ _))
      fun s hs y hy => (hlt s hs).trans_le hy
    calc P.real B ≤ P.real (Ioi a) := measureReal_mono (hB a (Finset.mem_insert_self _ _))
      _ = P.real (Ici a) * (1 - share P a) := ioi_eq P a
      _ ≤ P.real A * (∏ s ∈ S, (1 - share P s)) * (1 - share P a) :=
          mul_le_mul_of_nonneg_right h1 (sub_nonneg.2 (share_le_one P a))
      _ = _ := by ring

open Classical in
/-- What a row adds at the failure age `t`, for shares `h`. -/
noncomputable def factor (h : ℝ → ℝ) (u : Watched) (t : ℝ) : ℝ :=
  if u.failed = true ∧ u.age = t then h t else if u.entry < (t : WithBot ℝ) ∧ t ≤ u.age then 1 - h t else 1

/-- The product that bounds the likelihood: `∏ h_j ^ d_j (1 - h_j) ^ (r_j - d_j)`. -/
noncomputable def sharesLik (D : ι → Watched) (h : ℝ → ℝ) : ℝ :=
  ∏ t ∈ failTimes D, h t ^ deaths D t * (1 - h t) ^ (atRisk D t - deaths D t)

lemma factor_nonneg {h : ℝ → ℝ} (h0 : ∀ t, 0 ≤ h t) (h1 : ∀ t, h t ≤ 1) (u : Watched) (t : ℝ) : 0 ≤ factor h u t := by
  unfold factor; split_ifs <;> [exact h0 t; exact sub_nonneg.2 (h1 t); exact zero_le_one]

/-- The rows' factors, collected by the failure age. -/
lemma prod_factor (hD : ∀ i, (D i).Legal) {h : ℝ → ℝ} (h0 : ∀ t, 0 ≤ h t) (h1 : ∀ t, h t ≤ 1) :
    ∏ i, (∏ t ∈ failTimes D, factor h (D i) t) ^ (D i).n = sharesLik D h := by
  classical
  have e1 : ∀ i, (∏ t ∈ failTimes D, factor h (D i) t) ^ (D i).n = ∏ t ∈ failTimes D, factor h (D i) t ^ (D i).n :=
    fun i => (Real.finsetProd_rpow _ _ (fun t _ => factor_nonneg h0 h1 _ t) _).symm
  rw [Finset.prod_congr rfl fun i _ => e1 i, Finset.prod_comm]
  refine Finset.prod_congr rfl fun t _ => ?_
  have e2 : ∀ i, factor h (D i) t ^ (D i).n =
      h t ^ (if (D i).failed = true ∧ (D i).age = t then (D i).n else 0) *
      (1 - h t) ^ ((if (D i).entry < (t : WithBot ℝ) ∧ t ≤ (D i).age then (D i).n else 0) -
        (if (D i).failed = true ∧ (D i).age = t then (D i).n else 0)) := by
    intro i
    unfold factor
    by_cases hf : (D i).failed = true ∧ (D i).age = t
    · have : (D i).entry < (t : WithBot ℝ) ∧ t ≤ (D i).age := ⟨hf.2 ▸ (hD i).entry_lt hf.1, hf.2.ge⟩
      simp [hf, this]
    · by_cases hr : (D i).entry < (t : WithBot ℝ) ∧ t ≤ (D i).age <;> simp [hf, hr]
  have n0 : ∀ i, 0 ≤ (D i).n := fun i => (hD i).n_pos.le
  rw [Finset.prod_congr rfl fun i _ => e2 i, Finset.prod_mul_distrib]
  congr 1
  · rw [deaths, Real.rpow_sum_of_nonneg (h0 t)]; intro i _; split_ifs <;> [exact n0 i; exact le_rfl]
  · rw [atRisk, deaths, ← Finset.sum_sub_distrib, Real.rpow_sum_of_nonneg (sub_nonneg.2 (h1 t))]
    intro i _
    by_cases hf : (D i).failed = true ∧ (D i).age = t
    · have : (D i).entry < (t : WithBot ℝ) ∧ t ≤ (D i).age := ⟨hf.2 ▸ (hD i).entry_lt hf.1, hf.2.ge⟩
      simp [hf, this]
    · simp only [hf, ite_false, sub_zero]; split_ifs <;> [exact n0 i; exact le_rfl]

open Classical in
/-- A row's factors: one for its own failure, and one for each failure age that it lived past. -/
lemma prod_factor_row {u : Watched} (T : Finset ℝ) (h : ℝ → ℝ) (hT : u.failed = true → u.age ∈ T) :
    ∏ t ∈ T, factor h u t = if u.failed = true then
      h u.age * ∏ t ∈ T.filter (fun t : ℝ => u.entry < (t : WithBot ℝ) ∧ t < u.age), (1 - h t)
      else ∏ t ∈ T.filter (fun t : ℝ => u.entry < (t : WithBot ℝ) ∧ t ≤ u.age), (1 - h t) := by
  split_ifs with hf
  · rw [← Finset.mul_prod_erase _ _ (hT hf), Finset.prod_filter]
    congr 1
    · simp [factor, hf]
    · rw [← Finset.mul_prod_erase T _ (hT hf)]
      simp only [lt_irrefl, and_false, ite_false, one_mul]
      refine Finset.prod_congr rfl fun t ht => ?_
      have hne := Finset.ne_of_mem_erase ht
      simp [factor, hf, hne.symm, le_iff_lt_or_eq, hne]
  · rw [Finset.prod_filter]
    refine Finset.prod_congr rfl fun t _ => ?_
    simp [factor, hf]

lemma age_mem {i : ι} (h : (D i).failed = true) : (D i).age ∈ failTimes D :=
  Finset.mem_image.2 ⟨i, by simp [h], rfl⟩

/-- A row's chance is at most the product of its factors. -/
lemma chance_le [IsProbabilityMeasure P] {u : Watched} (hu : u.Legal) (ha : 0 < P.real (after u.entry)) (T : Finset ℝ)
    (hT : u.failed = true → u.age ∈ T) : u.chance P ≤ ∏ t ∈ T, factor (share P) u t := by
  classical
  rw [prod_factor_row T _ hT, Watched.chance, div_le_iff₀ ha]
  have up : ∀ s : ℝ, u.entry < (s : WithBot ℝ) → Ici s ⊆ after u.entry := fun s hs y hy =>
    lt_of_lt_of_le hs (WithBot.coe_le_coe.2 hy)
  split_ifs with hf
  · have := left_le P (T.filter fun t : ℝ => u.entry < (t : WithBot ℝ) ∧ t < u.age) (A := after u.entry)
      (fun s hs => up s (Finset.mem_filter.1 hs).2.1) (Ici u.age) (up _ (hu.entry_lt hf))
      fun s hs y hy => (Finset.mem_filter.1 hs).2.2.trans_le hy
    rw [← share_mul P u.age, mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ (share_nonneg P _)
    linarith
  · have := left_le P (T.filter fun t : ℝ => u.entry < (t : WithBot ℝ) ∧ t ≤ u.age) (A := after u.entry)
      (fun s hs => up s (Finset.mem_filter.1 hs).2.1) (Ioi u.age)
      (fun y hy => lt_of_le_of_lt hu.entry_le (WithBot.coe_lt_coe.2 hy))
      fun s hs y hy => (Finset.mem_filter.1 hs).2.2.trans_lt hy
    linarith

lemma chance_nonneg (P : Measure ℝ) (u : Watched) : 0 ≤ u.chance P := by
  unfold Watched.chance; split_ifs <;> positivity

/-- **The likelihood of any distribution is at most that of its shares at the failure ages.** -/
theorem lik_le_sharesLik (hD : ∀ i, (D i).Legal) [IsProbabilityMeasure P] (ha : Allowed D P) :
    lik D P ≤ sharesLik D (share P) := by
  rw [← prod_factor hD (share_nonneg P) (share_le_one P)]
  exact Finset.prod_le_prod₀ (fun i _ => Real.rpow_nonneg (chance_nonneg P _) _) fun i _ =>
    Real.rpow_le_rpow (chance_nonneg P _) (chance_le (hD i) (ha i) _ age_mem) (hD i).n_pos.le

/-! ## Each factor is highest at its share -/

/-- `h ^ d (1 - h) ^ (r - d)` is highest at `h = d / r`, and only there. -/
lemma one_time {d r h : ℝ} (hd : 0 < d) (hr : d ≤ r) (h0 : 0 ≤ h) (h1 : h ≤ 1) :
    h ^ d * (1 - h) ^ (r - d) ≤ (d / r) ^ d * (1 - d / r) ^ (r - d) ∧
      (h ≠ d / r → h ^ d * (1 - h) ^ (r - d) < (d / r) ^ d * (1 - d / r) ^ (r - d)) := by
  have r0 : 0 < r := hd.trans_le hr
  suffices H : h ≠ d / r → h ^ d * (1 - h) ^ (r - d) < (d / r) ^ d * (1 - d / r) ^ (r - d) by
    refine ⟨?_, H⟩
    rcases eq_or_ne h (d / r) with e | e
    · rw [e]
    · exact (H e).le
  intro hne
  rcases hr.eq_or_lt with e | hlt
  · subst e
    have : h ≠ 1 := by rwa [div_self hd.ne'] at hne
    simpa [div_self hd.ne'] using Real.rpow_lt_one h0 (lt_of_le_of_ne h1 this) hd
  · set p := d / r with hp
    have p0 : 0 < p := div_pos hd r0
    have p1 : 0 < 1 - p := by rw [sub_pos, hp, div_lt_one r0]; exact hlt
    have rd : 0 < r - d := sub_pos.2 hlt
    have pos : 0 < p ^ d * (1 - p) ^ (r - d) := by positivity
    rcases h0.eq_or_lt with e | h0
    · rw [← e, Real.zero_rpow hd.ne', zero_mul]; exact pos
    rcases h1.eq_or_lt with e | h1
    · rw [e, sub_self, Real.zero_rpow rd.ne', mul_zero]; exact pos
    have q1 : 0 < 1 - h := sub_pos.2 h1
    rw [← Real.log_lt_log_iff (by positivity) pos, Real.log_mul (by positivity) (by positivity),
      Real.log_mul (by positivity) (by positivity), Real.log_rpow h0, Real.log_rpow q1, Real.log_rpow p0, Real.log_rpow p1]
    have a := Real.log_lt_sub_one_of_pos (div_pos h0 p0) (fun e => hne ((div_eq_one_iff_eq p0.ne').1 e))
    have b := Real.log_le_sub_one_of_pos (div_pos q1 p1)
    rw [Real.log_div h0.ne' p0.ne'] at a
    rw [Real.log_div q1.ne' p1.ne'] at b
    have e1 : d * (h / p - 1) = r * h - d := by rw [hp]; field_simp
    have e2 : (r - d) * ((1 - h) / (1 - p) - 1) = r * (1 - h) - (r - d) := by
      have : 1 - p = (r - d) / r := by rw [hp]; field_simp
      rw [this]; field_simp
    nlinarith [mul_lt_mul_of_pos_left a hd, mul_le_mul_of_nonneg_left b rd.le]

lemma deaths_le_atRisk (hD : ∀ i, (D i).Legal) (t : ℝ) : deaths D t ≤ atRisk D t := by
  refine Finset.sum_le_sum fun i _ => ?_
  by_cases hf : (D i).failed = true ∧ (D i).age = t
  · have : (D i).entry < (t : WithBot ℝ) ∧ t ≤ (D i).age := ⟨hf.2 ▸ (hD i).entry_lt hf.1, hf.2.ge⟩
    simp [hf, this]
  · simp only [hf, ite_false]; split_ifs <;> [exact (hD i).n_pos.le; exact le_rfl]

lemma deaths_pos (hD : ∀ i, (D i).Legal) {t : ℝ} (ht : t ∈ failTimes D) : 0 < deaths D t := by
  obtain ⟨i, hi, rfl⟩ := Finset.mem_image.1 ht
  have hf := (Finset.mem_filter.1 hi).2
  refine Finset.sum_pos' (fun j _ => ?_) ⟨i, Finset.mem_univ _, ?_⟩
  · split_ifs <;> [exact (hD j).n_pos.le; exact le_rfl]
  · simpa [hf] using (hD i).n_pos

lemma kmShare_nonneg (hD : ∀ i, (D i).Legal) (t : ℝ) : 0 ≤ kmShare D t :=
  div_nonneg (Finset.sum_nonneg fun j _ => by split_ifs <;> [exact (hD j).n_pos.le; exact le_rfl])
    (Finset.sum_nonneg fun j _ => by split_ifs <;> [exact (hD j).n_pos.le; exact le_rfl])

lemma kmShare_le_one (hD : ∀ i, (D i).Legal) (t : ℝ) : kmShare D t ≤ 1 :=
  div_le_one_of_le₀ (deaths_le_atRisk hD t)
    (Finset.sum_nonneg fun j _ => by split_ifs <;> [exact (hD j).n_pos.le; exact le_rfl])

lemma time_factor_pos {d r : ℝ} (hd : 0 < d) (hr : d ≤ r) : 0 < (d / r) ^ d * (1 - d / r) ^ (r - d) := by
  have r0 : 0 < r := hd.trans_le hr
  rcases hr.eq_or_lt with e | hlt
  · subst e; simp [div_self hd.ne']
  · have : 0 < 1 - d / r := by rw [sub_pos, div_lt_one r0]; exact hlt
    positivity

lemma sharesLik_km_pos (hD : ∀ i, (D i).Legal) : 0 < sharesLik D (kmShare D) :=
  Finset.prod_pos fun t ht => time_factor_pos (deaths_pos hD ht) (deaths_le_atRisk hD t)

/-- The product is highest at the Kaplan-Meier shares. -/
theorem sharesLik_le (hD : ∀ i, (D i).Legal) {h : ℝ → ℝ} (h0 : ∀ t, 0 ≤ h t) (h1 : ∀ t, h t ≤ 1) :
    sharesLik D h ≤ sharesLik D (kmShare D) :=
  Finset.prod_le_prod₀ (fun t _ => mul_nonneg (Real.rpow_nonneg (h0 t) _) (Real.rpow_nonneg (sub_nonneg.2 (h1 t)) _))
    fun t ht => (one_time (deaths_pos hD ht) (deaths_le_atRisk hD t) (h0 t) (h1 t)).1

/-- And only there. -/
theorem shares_of_sharesLik_eq (hD : ∀ i, (D i).Legal) {h : ℝ → ℝ} (h0 : ∀ t, 0 ≤ h t) (h1 : ∀ t, h t ≤ 1)
    (he : sharesLik D (kmShare D) ≤ sharesLik D h) : ∀ t ∈ failTimes D, h t = kmShare D t := by
  by_contra hc
  push Not at hc
  obtain ⟨t, ht, hne⟩ := hc
  have pos : 0 < sharesLik D h := (sharesLik_km_pos hD).trans_le he
  have nn : ∀ s ∈ failTimes D, 0 ≤ h s ^ deaths D s * (1 - h s) ^ (atRisk D s - deaths D s) := fun s _ =>
    mul_nonneg (Real.rpow_nonneg (h0 s) _) (Real.rpow_nonneg (sub_nonneg.2 (h1 s)) _)
  refine (Finset.prod_lt_prod₀ (fun s hs => lt_of_le_of_ne (nn s hs) fun e => ?_)
    (fun s hs => (one_time (deaths_pos hD hs) (deaths_le_atRisk hD s) (h0 s) (h1 s)).1)
    ⟨t, ht, (one_time (deaths_pos hD ht) (deaths_le_atRisk hD t) (h0 t) (h1 t)).2 hne⟩).not_ge he
  exact pos.ne' (Finset.prod_eq_zero hs e.symm)

/-! ## From shares to a distribution -/

/-- There is a distribution with any given shares at finitely many ages, and all that is left at `z`. -/
lemma exists_curve (T : Finset ℝ) {h : ℝ → ℝ} (h0 : ∀ t, 0 ≤ h t) (h1 : ∀ t, h t ≤ 1) (z : ℝ) (hz : ∀ s ∈ T, s < z) :
    ∃ Q : Measure ℝ, IsProbabilityMeasure Q ∧ ∀ t < z, Q.real (Ioi t) = ∏ s ∈ T.filter (· ≤ t), (1 - h s) := by
  induction T using Finset.induction_on_min with
  | empty => exact ⟨Measure.dirac z, inferInstance, fun t ht => by simp [measureReal_def, ht]⟩
  | insert a S hlt ih =>
    obtain ⟨Q, hQ, hc⟩ := ih fun s hs => hz s (Finset.mem_insert_of_mem hs)
    have ha : a ∉ S := fun h => (hlt a h).false
    refine ⟨ENNReal.ofReal (h a) • Measure.dirac a + ENNReal.ofReal (1 - h a) • Q, ⟨?_⟩, fun t ht => ?_⟩
    · simp [← ENNReal.ofReal_add (h0 a) (sub_nonneg.2 (h1 a))]
    · have e : (ENNReal.ofReal (h a) • Measure.dirac a + ENNReal.ofReal (1 - h a) • Q).real (Ioi t) =
          h a * (Measure.dirac a).real (Ioi t) + (1 - h a) * Q.real (Ioi t) := by
        rw [measureReal_add_apply (ENNReal.mul_ne_top ENNReal.ofReal_ne_top (measure_ne_top _ _)) (ENNReal.mul_ne_top ENNReal.ofReal_ne_top (measure_ne_top _ _)), measureReal_ennreal_smul_apply, measureReal_ennreal_smul_apply,
          ENNReal.toReal_ofReal (h0 a), ENNReal.toReal_ofReal (sub_nonneg.2 (h1 a))]
      rw [e, hc t ht, Finset.filter_insert]
      by_cases hat : a ≤ t
      · rw [ite_eq_left hat, Finset.prod_insert (by simp [ha])]
        simp [measureReal_def, hat]
      · have : S.filter (· ≤ t) = ∅ := Finset.filter_eq_empty_iff.2 fun s hs hst => hat ((hlt s hs).le.trans hst)
        rw [ite_eq_right hat, this]
        simp [measureReal_def, not_le.1 hat]

/-- There is a distribution with the curve of any shares, up to the last age seen. -/
theorem exists_hasCurve (D : ι → Watched) {h : ℝ → ℝ} (h0 : ∀ t, 0 ≤ h t) (h1 : ∀ t, h t ≤ 1) :
    ∃ Q : Measure ℝ, IsProbabilityMeasure Q ∧ HasCurve D Q (curve D h) := by
  obtain ⟨m, hm⟩ := (Set.finite_range fun i => (D i).age).bddAbove
  obtain ⟨z, hz⟩ : ∃ z, m < z := exists_gt m
  have hz' : ∀ i, (D i).age < z := fun i => (hm (mem_range_self i)).trans_lt hz
  obtain ⟨Q, hQ, hc⟩ := exists_curve (failTimes D) h0 h1 z fun s hs => by
    obtain ⟨i, _, rfl⟩ := Finset.mem_image.1 hs; exact hz' i
  exact ⟨Q, hQ, fun t ⟨i, hi⟩ => hc t (hi.trans_lt (hz' i))⟩

/-- What a distribution with such a curve has from `x` on. -/
lemma ici_of_curve [IsProbabilityMeasure P] {h : ℝ → ℝ} (hc : HasCurve D P (curve D h)) {x : ℝ} (hx : ∃ i, x ≤ (D i).age) :
    P.real (Ici x) = ∏ s ∈ (failTimes D).filter (· < x), (1 - h s) := by
  classical
  -- an age `a` before `x` with no failure age from `a` on until `x`
  obtain ⟨a, hax, ha⟩ : ∃ a < x, ∀ s ∈ failTimes D, s < x → s ≤ a := by
    by_cases hne : ((failTimes D).filter (· < x)).Nonempty
    · exact ⟨_, (Finset.mem_filter.1 (Finset.max'_mem _ hne)).2, fun s hs hsx =>
        Finset.le_max' _ _ (Finset.mem_filter.2 ⟨hs, hsx⟩)⟩
    · exact ⟨x - 1, by linarith, fun s hs hsx => absurd ⟨s, Finset.mem_filter.2 ⟨hs, hsx⟩⟩ hne⟩
  obtain ⟨i, hi⟩ := hx
  have hcu : ∀ u, a ≤ u → u < x → P.real (Ioi u) = ∏ s ∈ (failTimes D).filter (· < x), (1 - h s) := fun u hau hux => by
    rw [hc u ⟨i, hux.le.trans hi⟩, curve]
    congr 1
    ext s; simp only [Finset.mem_filter, and_congr_right_iff]
    exact fun hs => ⟨fun h => h.trans_lt hux, fun h => (ha s hs h).trans hau⟩
  have hnull : P (Ioo a x) = 0 := by
    have : Ioo a x ⊆ ⋃ q : {q : ℚ // a < q ∧ (q : ℝ) < x}, Ioc a (q : ℝ) := fun y hy => by
      obtain ⟨q, hq1, hq2⟩ := exists_rat_btwn hy.2
      exact mem_iUnion.2 ⟨⟨q, hy.1.trans hq1, hq2⟩, hy.1, hq1.le⟩
    refine measure_mono_null this (measure_iUnion_null fun q => ?_)
    have e : P.real (Ioi a) = P.real (Ioc a (q : ℝ)) + P.real (Ioi (q : ℝ)) := by
      rw [← measureReal_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi, Ioc_union_Ioi_eq_Ioi q.2.1.le]
    rw [hcu a le_rfl hax, hcu q q.2.1.le q.2.2] at e
    have : P.real (Ioc a (q : ℝ)) = 0 := by linarith
    exact (measureReal_eq_zero_iff).1 this
  have e : P.real (Ioi a) = P.real (Ioo a x) + P.real (Ici x) := by
    have dj : Disjoint (Ioo a x) (Ici x) := disjoint_left.2 fun y h1 h2 => (mem_Ioo.1 h1).2.not_ge h2
    rw [← measureReal_union dj measurableSet_Ici, Ioo_union_Ici_eq_Ioi hax]
  rw [← hcu a le_rfl hax, e, measureReal_def (s := Ioo a x), hnull]; simp

/-- Such a distribution has the shares of its curve, wherever something is left. -/
lemma mass_of_curve [IsProbabilityMeasure P] {h : ℝ → ℝ} (hc : HasCurve D P (curve D h)) {x : ℝ} (hx : x ∈ failTimes D) :
    P.real {x} = h x * ∏ s ∈ (failTimes D).filter (· < x), (1 - h s) := by
  classical
  have hx' : ∃ i, x ≤ (D i).age := by obtain ⟨i, _, rfl⟩ := Finset.mem_image.1 hx; exact ⟨i, le_rfl⟩
  have e := ioi_eq P x
  rw [mul_sub, mul_one, mul_comm _ (share P x), share_mul, ici_of_curve hc hx', hc x hx', curve] at e
  have : (failTimes D).filter (· ≤ x) = insert x ((failTimes D).filter (· < x)) := by
    ext s; simp only [Finset.mem_filter, Finset.mem_insert, le_iff_eq_or_lt]
    constructor
    · rintro ⟨h1, h2 | h2⟩ <;> [exact Or.inl h2; exact Or.inr ⟨h1, h2⟩]
    · rintro (h1 | h1) <;> [exact ⟨h1 ▸ hx, Or.inl h1⟩; exact ⟨h1.1, Or.inr h1.2⟩]
  rw [this, Finset.prod_insert (by simp)] at e
  linarith

lemma after_of_curve [IsProbabilityMeasure P] {h : ℝ → ℝ} (hc : HasCurve D P (curve D h)) (hD : ∀ i, (D i).Legal) (i : ι) :
    P.real (after (D i).entry) = atEntry (curve D h) (D i).entry := by
  have hl := (hD i).entry_le
  generalize (D i).entry = e at hl ⊢
  induction e using WithBot.recBotCoe with
  | bot => simp [after, atEntry]
  | coe t =>
    have : after (t : WithBot ℝ) = Ioi t := by ext y; simp [after]
    rw [this, hc t ⟨i, WithBot.coe_le_coe.1 hl⟩]; rfl

/-- A row's chance under a distribution with a curve is the product of its factors. -/
lemma chance_of_curve [IsProbabilityMeasure P] {h : ℝ → ℝ} (hc : HasCurve D P (curve D h)) (hD : ∀ i, (D i).Legal) (i : ι)
    (hpos : 0 < atEntry (curve D h) (D i).entry) :
    (D i).chance P = ∏ t ∈ failTimes D, factor h (D i) t := by
  classical
  rw [prod_factor_row _ _ age_mem, Watched.chance, after_of_curve hc hD i, div_eq_iff hpos.ne']
  -- the curve at the entry, as a product
  have hE : atEntry (curve D h) (D i).entry =
      ∏ s ∈ (failTimes D).filter (fun s : ℝ => (s : WithBot ℝ) ≤ (D i).entry), (1 - h s) := by
    generalize (D i).entry = e
    induction e using WithBot.recBotCoe with
    | bot => simp [atEntry]
    | coe t => simp [atEntry, curve]
  have join : ∀ (p : ℝ → Prop), (∀ s : ℝ, (s : WithBot ℝ) ≤ (D i).entry → s ∈ failTimes D → p s) →
      ∏ s ∈ (failTimes D).filter p, (1 - h s) =
        (∏ s ∈ (failTimes D).filter (fun s : ℝ => (D i).entry < (s : WithBot ℝ) ∧ p s), (1 - h s)) *
          ∏ s ∈ (failTimes D).filter (fun s : ℝ => (s : WithBot ℝ) ≤ (D i).entry), (1 - h s) := fun p hp => by
    rw [← Finset.prod_union]
    · congr 1
      ext s; simp only [Finset.mem_filter, Finset.mem_union]
      rcases lt_or_ge (D i).entry (s : WithBot ℝ) with hs | hs
      · simp [hs, hs.not_ge]
      · constructor
        · rintro ⟨a, _⟩; exact Or.inr ⟨a, hs⟩
        · rintro (⟨a, _, b⟩ | ⟨a, _⟩) <;> [exact ⟨a, b⟩; exact ⟨a, hp s hs a⟩]
    · rw [Finset.disjoint_filter]; exact fun s _ h1 h2 => h1.1.not_ge h2
  split_ifs with hf
  · rw [mass_of_curve hc (age_mem hf), hE, mul_assoc]
    congr 1
    exact join (· < (D i).age) fun s hs _ => WithBot.coe_lt_coe.1 (hs.trans_lt ((hD i).entry_lt hf))
  · rw [hc _ ⟨i, le_rfl⟩, curve, hE]
    exact join (· ≤ (D i).age) fun s hs _ => WithBot.coe_le_coe.1 (hs.trans (hD i).entry_le)

/-- **The likelihood of a distribution with a curve is the product of its shares**, if the curve is above 0 at every entry. -/
theorem lik_of_curve [IsProbabilityMeasure P] (hD : ∀ i, (D i).Legal) {h : ℝ → ℝ} (h0 : ∀ t, 0 ≤ h t) (h1 : ∀ t, h t ≤ 1)
    (hc : HasCurve D P (curve D h)) (hpos : ∀ i, 0 < atEntry (curve D h) (D i).entry) : lik D P = sharesLik D h := by
  rw [← prod_factor hD h0 h1, lik]
  exact Finset.prod_congr rfl fun i _ => by rw [chance_of_curve hc hD i (hpos i)]

/-! ## Theorem 6 -/

lemma curve_nonneg {h : ℝ → ℝ} (h1 : ∀ t, h t ≤ 1) (t : ℝ) : 0 ≤ curve D h t :=
  Finset.prod_nonneg fun s _ => sub_nonneg.2 (h1 s)

lemma atEntry_pos {S : ℝ → ℝ} (h : ∀ t, 0 < S t) (e : WithBot ℝ) : 0 < atEntry S e := by
  induction e using WithBot.recBotCoe with
  | bot => exact one_pos
  | coe t => exact h t

/-- There is a distribution with the Kaplan-Meier curve. -/
theorem exists_kaplan_meier (hD : ∀ i, (D i).Legal) :
    ∃ Q : Measure ℝ, IsProbabilityMeasure Q ∧ HasCurve D Q (kaplanMeier D) :=
  exists_hasCurve D (kmShare_nonneg hD) (kmShare_le_one hD)

/-- **If the Kaplan-Meier estimate is above 0 at every entry, it is a best answer**: no distribution whatever is more likely. -/
theorem kaplan_meier_best (hD : ∀ i, (D i).Legal) (hpos : ∀ i, 0 < atEntry (kaplanMeier D) (D i).entry)
    [hP : IsProbabilityMeasure P] (hc : HasCurve D P (kaplanMeier D)) : Best D P := by
  refine ⟨hP, fun i => ?_, fun Q hQ ha => ?_⟩
  · rw [after_of_curve hc hD i]; exact hpos i
  · rw [lik_of_curve hD (kmShare_nonneg hD) (kmShare_le_one hD) hc hpos]
    exact (lik_le_sharesLik hD ha).trans (sharesLik_le hD (share_nonneg Q) (share_le_one Q))

open Filter Topology in
/-- Whether or not there is a best answer, some distributions come as near as one likes to the product of the Kaplan-Meier shares. -/
theorem lik_near (hD : ∀ i, (D i).Legal) {c : ℝ} (hc : c < sharesLik D (kmShare D)) :
    ∃ Q : Measure ℝ, IsProbabilityMeasure Q ∧ Allowed D Q ∧ c < lik D Q := by
  let g : ℝ → ℝ → ℝ := fun ε t => kmShare D t * (1 - ε)
  have ht : Tendsto (fun ε => sharesLik D (g ε)) (𝓝[>] 0) (𝓝 (sharesLik D (g 0))) := by
    refine Tendsto.mono_left ?_ nhdsWithin_le_nhds
    refine tendsto_finsetProd _ fun t ht => ?_
    have c1 : ContinuousAt (fun ε : ℝ => g ε t) 0 := by fun_prop
    exact (c1.rpow_const (Or.inr (deaths_pos hD ht).le)).mul
      ((continuousAt_const.sub c1).rpow_const (Or.inr (sub_nonneg.2 (deaths_le_atRisk hD t))))
  have e0 : g 0 = kmShare D := by ext t; simp [g]
  rw [e0] at ht
  have hev : ∀ᶠ ε in 𝓝[>] (0 : ℝ), c < sharesLik D (g ε) ∧ ε ∈ Ioo (0 : ℝ) 1 :=
    (ht.eventually_const_lt hc).and (Ioo_mem_nhdsGT one_pos)
  obtain ⟨ε, h1, h2, h3⟩ := hev.exists
  have g0 : ∀ t, 0 ≤ g ε t := fun t => mul_nonneg (kmShare_nonneg hD t) (by linarith)
  have g1 : ∀ t, g ε t < 1 := fun t => by
    have a := kmShare_nonneg hD t; have b := kmShare_le_one hD t
    simp only [g]; nlinarith
  obtain ⟨Q, hQ, hQc⟩ := exists_hasCurve D g0 fun t => (g1 t).le
  have pos : ∀ i, 0 < atEntry (curve D (g ε)) (D i).entry := fun i =>
    atEntry_pos (fun t => Finset.prod_pos fun s _ => sub_pos.2 (g1 s)) _
  refine ⟨Q, hQ, fun i => ?_, ?_⟩
  · rw [after_of_curve hQc hD i]; exact pos i
  · rw [lik_of_curve hD g0 (fun t => (g1 t).le) hQc pos]; exact h1

/-- **At every best answer the share that fails at each failure age is the Kaplan-Meier share.** -/
theorem best_shares (hD : ∀ i, (D i).Legal) (hB : Best D P) : ∀ t ∈ failTimes D, share P t = kmShare D t := by
  obtain ⟨hP, ha, hb⟩ := hB
  refine shares_of_sharesLik_eq hD (share_nonneg P) (share_le_one P) (le_trans ?_ (lik_le_sharesLik hD ha))
  by_contra hc
  obtain ⟨Q, hQ, hQa, hlt⟩ := lik_near hD (not_le.1 hc)
  exact (hb Q hQ hQa).not_gt hlt

lemma km_zero_iff (hD : ∀ i, (D i).Legal) (e : WithBot ℝ) :
    ¬0 < atEntry (kaplanMeier D) e ↔ ∃ t ∈ failTimes D, (t : WithBot ℝ) ≤ e ∧ deaths D t = atRisk D t := by
  induction e using WithBot.recBotCoe with
  | bot => simp [atEntry]
  | coe a =>
    have h0 : 0 ≤ atEntry (kaplanMeier D) (a : WithBot ℝ) := curve_nonneg (kmShare_le_one hD) a
    rw [show ¬0 < atEntry (kaplanMeier D) (a : WithBot ℝ) ↔ atEntry (kaplanMeier D) (a : WithBot ℝ) = 0 from
      ⟨fun h => le_antisymm (not_lt.1 h) h0, fun h => by rw [h]; exact lt_irrefl _⟩]
    change curve D (kmShare D) a = 0 ↔ _
    rw [curve, Finset.prod_eq_zero_iff]
    constructor
    · rintro ⟨t, ht, h⟩
      rw [Finset.mem_filter] at ht
      refine ⟨t, ht.1, WithBot.coe_le_coe.2 ht.2, ?_⟩
      have r0 : atRisk D t ≠ 0 := ((deaths_pos hD ht.1).trans_le (deaths_le_atRisk hD t)).ne'
      rw [kmShare, sub_eq_zero, eq_comm, div_eq_one_iff_eq r0] at h
      exact h
    · rintro ⟨t, ht, h1, h2⟩
      have r0 : atRisk D t ≠ 0 := ((deaths_pos hD ht).trans_le (deaths_le_atRisk hD t)).ne'
      exact ⟨t, Finset.mem_filter.2 ⟨ht, WithBot.coe_le_coe.1 h1⟩, by rw [kmShare, h2, div_self r0, sub_self]⟩

/-- **Theorem 6.** There is a best answer exactly if the Kaplan-Meier estimate is above 0 at every entry. -/
theorem kaplan_meier_iff (hD : ∀ i, (D i).Legal) :
    (∃ P : Measure ℝ, Best D P) ↔ ∀ i, 0 < atEntry (kaplanMeier D) (D i).entry := by
  constructor
  · rintro ⟨P, hB⟩ i
    by_contra hc
    obtain ⟨t, ht, h1, h2⟩ := (km_zero_iff hD _).1 hc
    have hs := best_shares hD hB t ht
    have := hB.1
    have r0 : atRisk D t ≠ 0 := ((deaths_pos hD ht).trans_le (deaths_le_atRisk hD t)).ne'
    rw [kmShare, h2, div_self r0] at hs
    have h0 : P.real (Ioi t) = 0 := by rw [ioi_eq, hs, sub_self, mul_zero]
    refine (hB.2.1 i).not_ge (h0 ▸ measureReal_mono fun y hy => ?_)
    exact WithBot.coe_lt_coe.1 (h1.trans_lt hy)
  · intro h
    obtain ⟨Q, hQ, hc⟩ := exists_kaplan_meier hD
    exact ⟨Q, kaplan_meier_best hD h hc⟩

/-- **In plain words:** there is none exactly if at some age every unit that is watched fails, and another unit enters at that age or later. -/
theorem kaplan_meier_iff_plain (hD : ∀ i, (D i).Legal) :
    (¬∃ P : Measure ℝ, Best D P) ↔
      ∃ t ∈ failTimes D, deaths D t = atRisk D t ∧ ∃ i, (t : WithBot ℝ) ≤ (D i).entry := by
  rw [kaplan_meier_iff hD]
  push Not
  constructor
  · rintro ⟨i, hi⟩
    obtain ⟨t, ht, h1, h2⟩ := (km_zero_iff hD _).1 hi.not_gt
    exact ⟨t, ht, h2, i, h1⟩
  · rintro ⟨t, ht, h2, i, h1⟩
    exact ⟨i, not_lt.1 ((km_zero_iff hD _).2 ⟨t, ht, h1, h2⟩)⟩

/-- If there is no best answer, the product is still never reached. With `lik_near` it is the least upper bound. -/
theorem lik_lt_of_no_best (hD : ∀ i, (D i).Legal) (hn : ¬∃ P : Measure ℝ, Best D P)
    [hP : IsProbabilityMeasure P] (ha : Allowed D P) : lik D P < sharesLik D (kmShare D) := by
  refine lt_of_le_of_ne ((lik_le_sharesLik hD ha).trans (sharesLik_le hD (share_nonneg P) (share_le_one P))) fun e => hn ⟨P, hP, ha, fun Q hQ hQa => ?_⟩
  rw [e]
  exact (lik_le_sharesLik hD hQa).trans (sharesLik_le hD (share_nonneg Q) (share_le_one Q))

/-! ## Two curves that are not best -/

/-- A curve with another share at some failure age is not a best answer. -/
theorem not_best_of_share (hD : ∀ i, (D i).Legal) {g : ℝ → ℝ} {t : ℝ} (ht : t ∈ failTimes D) (hne : g t ≠ kmShare D t)
    (hc : HasCurve D P (curve D g)) : ¬Best D P := by
  intro hB
  have := hB.1
  have hs := best_shares hD hB t ht
  have hx : ∃ i, t ≤ (D i).age := by obtain ⟨i, _, rfl⟩ := Finset.mem_image.1 ht; exact ⟨i, le_rfl⟩
  have pos : 0 < kmShare D t := div_pos (deaths_pos hD ht) ((deaths_pos hD ht).trans_le (deaths_le_atRisk hD t))
  have h0 : P.real (Ici t) ≠ 0 := fun h => by rw [← hs, share, h, div_zero] at pos; exact pos.false
  apply hne
  rw [← hs, share, eq_div_iff h0, mass_of_curve hc ht, ici_of_curve hc hx]

/-- The Nelson-Aalen curve, `exp (-∑ d_j / r_j)`. -/
noncomputable def nelsonAalen (D : ι → Watched) (t : ℝ) : ℝ :=
  Real.exp (-∑ s ∈ (failTimes D).filter (· ≤ t), deaths D s / atRisk D s)

/-- The Fleming-Harrington curve for whole counts, `exp (-∑ (1 / r_j + 1 / (r_j - 1) + ... + 1 / (r_j - d_j + 1)))`. -/
noncomputable def flemingHarrington (D : ι → Watched) (d : ℝ → ℕ) (t : ℝ) : ℝ :=
  Real.exp (-∑ s ∈ (failTimes D).filter (· ≤ t), ∑ l ∈ Finset.range (d s), 1 / (atRisk D s - l))

lemma exp_curve (H : ℝ → ℝ) (t : ℝ) :
    Real.exp (-∑ s ∈ (failTimes D).filter (· ≤ t), H s) = curve D (fun s => 1 - Real.exp (-H s)) t := by
  rw [curve, ← Finset.sum_neg_distrib, Real.exp_sum]; simp

/-- **With any failure the Nelson-Aalen curve is not a best answer.** -/
theorem nelson_aalen_not_best (hD : ∀ i, (D i).Legal) (hf : ∃ i, (D i).failed = true) (hc : HasCurve D P (nelsonAalen D)) :
    ¬Best D P := by
  obtain ⟨i, hi⟩ := hf
  have ht := age_mem hi
  have e : nelsonAalen D = curve D fun s => 1 - Real.exp (-kmShare D s) := funext fun t => exp_curve _ t
  rw [e] at hc
  refine not_best_of_share hD ht (ne_of_lt ?_) hc
  have pos : 0 < kmShare D (D i).age :=
    div_pos (deaths_pos hD ht) ((deaths_pos hD ht).trans_le (deaths_le_atRisk hD _))
  have := Real.add_one_lt_exp (neg_ne_zero.2 pos.ne')
  linarith

lemma fh_share {r : ℝ} {d : ℕ} (hd : 0 < d) (hr : (d : ℝ) ≤ r) :
    (r - d) / r < Real.exp (-∑ l ∈ Finset.range d, 1 / (r - l)) := by
  have key : ∀ k : ℕ, (k : ℝ) < r → (r - k) / r ≤ Real.exp (-∑ l ∈ Finset.range k, 1 / (r - l)) := by
    intro k
    induction k with
    | zero => intro h; simp [div_self (show r ≠ 0 by simpa using h.ne')]
    | succ k ih =>
      intro h
      push_cast at h
      have hk : (0 : ℝ) < r - k := by linarith
      have r0 : 0 < r := lt_of_le_of_lt (by positivity) h
      rw [Finset.sum_range_succ, neg_add, Real.exp_add]
      have a := ih (by linarith)
      have b := Real.add_one_le_exp (-(1 / (r - k)))
      have e : (r - (k + 1 : ℕ)) / r = (r - k) / r * (-(1 / (r - k)) + 1) := by push_cast; field_simp; ring
      rw [e]
      have : 0 ≤ -(1 / (r - k)) + 1 := by rw [neg_add_eq_sub, sub_nonneg, div_le_one hk]; linarith
      exact mul_le_mul a b this (Real.exp_pos _).le
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hd.ne'
  push_cast at hr
  have hk : (0 : ℝ) < r - k := by linarith
  have r0 : 0 < r := lt_of_lt_of_le (by positivity) hr
  rw [Finset.sum_range_succ, neg_add, Real.exp_add]
  have a := key k (by linarith)
  have b := Real.add_one_lt_exp (neg_ne_zero.2 (one_div_pos.2 hk).ne')
  have e : (r - (k + 1 : ℕ)) / r = (r - k) / r * (-(1 / (r - k)) + 1) := by push_cast; field_simp; ring
  rw [Nat.succ_eq_add_one, e]
  have p : 0 < (r - k) / r := div_pos hk r0
  exact (mul_lt_mul_of_pos_left b p).trans_le (mul_le_mul_of_nonneg_right a (Real.exp_pos _).le)

/-- **With any failure Fleming and Harrington's curve is not a best answer.** `d t` is the number that failed at `t`, a whole number. -/
theorem fleming_harrington_not_best (hD : ∀ i, (D i).Legal) (hf : ∃ i, (D i).failed = true) {d : ℝ → ℕ}
    (hd : ∀ t ∈ failTimes D, deaths D t = d t) (hc : HasCurve D P (flemingHarrington D d)) : ¬Best D P := by
  obtain ⟨i, hi⟩ := hf
  have ht := age_mem hi
  have e : flemingHarrington D d =
      curve D fun s => 1 - Real.exp (-∑ l ∈ Finset.range (d s), 1 / (atRisk D s - l)) := funext fun t => exp_curve _ t
  rw [e] at hc
  refine not_best_of_share hD ht (ne_of_lt ?_) hc
  have p := deaths_pos hD ht
  have q := deaths_le_atRisk hD (D i).age
  have r0 := p.trans_le q
  rw [hd _ ht] at p q
  have := fh_share (Nat.cast_pos.1 p) q
  rw [sub_div, div_self r0.ne'] at this
  rw [kmShare, hd _ ht]; linarith

end Surpyval.NP

#print axioms Surpyval.NP.kaplan_meier_iff
#print axioms Surpyval.NP.kaplan_meier_iff_plain
#print axioms Surpyval.NP.kaplan_meier_best
#print axioms Surpyval.NP.exists_kaplan_meier
#print axioms Surpyval.NP.best_shares
#print axioms Surpyval.NP.lik_near
#print axioms Surpyval.NP.lik_lt_of_no_best
#print axioms Surpyval.NP.nelson_aalen_not_best
#print axioms Surpyval.NP.fleming_harrington_not_best
#print axioms Surpyval.NP.lik_le_sharesLik
