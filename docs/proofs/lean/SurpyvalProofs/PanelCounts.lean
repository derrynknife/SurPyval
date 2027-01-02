import SurpyvalProofs.PanelData

/-!
# The mean function of panel counts

**Theorems 18, 19 and 21** of `docs/proofs/nonparametric.rst`, for the likelihood and the pseudo-likelihood at once: both are products over rows of `PanelData.lean`.

* `exists_panelBest`, `panel_no_lower_peak`, `zero_panelBest`: Theorem 18.
* `panel_ceiling`, `panel_best_of_gain`: Theorem 19, the ceiling over every mean function from any fit in hand.
* `isotonic_panelBest`: Theorem 21. For the pseudo-likelihood the isotonic regression of the mean counts is the best mean function.
-/

set_option linter.unusedSectionVars false

open Set Filter Topology

namespace Surpyval.NP

variable {ρ : Type*} [Fintype ρ] {C : ρ → Count} {L L' : ℝ → ℝ}

lemma rise_nonneg {r : Count} (h : r.Legal) (hL : IsMean L) : 0 ≤ r.rise L :=
  sub_nonneg.2 (hL.mono (mem_Ici.2 h.since_nonneg) (mem_Ici.2 (h.since_nonneg.trans h.since_lt.le)) h.since_lt.le)

lemma chance_nonneg' {r : Count} (h : r.Legal) (hL : IsMean L) : 0 ≤ r.chance L :=
  div_nonneg (mul_nonneg (Real.exp_pos _).le (pow_nonneg (mul_nonneg h.weight_pos.le (rise_nonneg h hL)) _)) (Nat.cast_nonneg _)

lemma chance_le_one {r : Count} (h : r.Legal) (hL : IsMean L) : r.chance L ≤ 1 := by
  have x0 := mul_nonneg h.weight_pos.le (rise_nonneg h hL)
  have := Real.pow_div_factorial_le_exp _ x0 r.events
  calc r.chance L = Real.exp (-(r.weight * r.rise L)) * ((r.weight * r.rise L) ^ r.events / r.events.factorial) := by rw [Count.chance]; ring
    _ ≤ Real.exp (-(r.weight * r.rise L)) * Real.exp (r.weight * r.rise L) := mul_le_mul_of_nonneg_left this (Real.exp_pos _).le
    _ = 1 := by rw [← Real.exp_add]; simp

/-- A row that can have happened has a chance above 0. -/
lemma chance_pos' {r : Count} (h : r.Legal) (hL : r.events = 0 ∨ 0 < r.rise L) : 0 < r.chance L := by
  refine div_pos (mul_pos (Real.exp_pos _) ?_) (Nat.cast_pos.2 (Nat.factorial_pos _))
  rcases hL with e | e
  · rw [e, pow_zero]; exact one_pos
  · exact pow_pos (mul_pos h.weight_pos e) _

lemma events_or_rise {r : Count} (h : r.Legal) (hL : IsMean L) (hp : 0 < r.chance L) : r.events = 0 ∨ 0 < r.rise L := by
  by_contra hc
  push Not at hc
  have : r.rise L = 0 := le_antisymm hc.2 (rise_nonneg h hL)
  rw [Count.chance, this, mul_zero, zero_pow hc.1] at hp
  simp at hp

/-! ## Any mean function, on finitely many times, is a sum of steps -/

open Classical in
lemma exists_steps (S : Finset ℝ) (hS : ∀ s ∈ S, 0 ≤ s) (hL : IsMean L) :
    ∃ δ : ℝ → ℝ, (∀ e, 0 ≤ δ e) ∧ ∀ a ∈ S, ∀ b ∈ S, a ≤ b → L b - L a = ∑ e ∈ S with a < e ∧ e ≤ b, δ e := by
  induction S using Finset.induction_on_max with
  | empty => exact ⟨fun _ => 0, fun _ => le_rfl, fun a ha => absurd ha (Finset.notMem_empty _)⟩
  | insert m S hlt ih =>
    obtain ⟨δ, h0, h⟩ := ih fun s hs => hS s (Finset.mem_insert_of_mem hs)
    have hm : m ∉ S := fun h => (hlt m h).false
    by_cases hne : S.Nonempty
    · set p := S.max' hne with hp
      have hpS : p ∈ S := Finset.max'_mem _ _
      have step : 0 ≤ L m - L p := sub_nonneg.2 (hL.mono (hS p (Finset.mem_insert_of_mem hpS)) (hS m (Finset.mem_insert_self _ _)) (hlt p hpS).le)
      refine ⟨Function.update δ m (L m - L p), fun e => ?_, fun a ha b hb hab => ?_⟩
      · by_cases e' : e = m
        · rw [e', Function.update_self]; exact step
        · rw [Function.update_of_ne e']; exact h0 e
      have same : ∀ A ⊆ S, ∑ e ∈ A, Function.update δ m (L m - L p) e = ∑ e ∈ A, δ e := fun A hA =>
        Finset.sum_congr rfl fun e he => Function.update_of_ne (fun e' : e = m => hm (by rw [← e']; exact hA he)) _ _
      rcases Finset.mem_insert.1 ha with rfl | haS
      · have : b = a := by
          rcases Finset.mem_insert.1 hb with e | hb
          · exact e
          · exact absurd hab (hlt b hb).not_ge
        rw [this, sub_self, Finset.sum_eq_zero]
        intro e he; have := (Finset.mem_filter.1 he).2; linarith [this.1, this.2]
      rcases Finset.mem_insert.1 hb with e | hbS
      · rw [e, Finset.filter_insert, ite_eq_left ⟨hlt a haS, le_rfl⟩, Finset.sum_insert (fun h => hm (Finset.mem_filter.1 h).1), Function.update_self]
        have e1 : S.filter (fun e => a < e ∧ e ≤ m) = S.filter fun e => a < e ∧ e ≤ p := by
          ext e; simp only [Finset.mem_filter, and_congr_right_iff]
          exact fun he _ => ⟨fun _ => Finset.le_max' _ _ he, fun _ => (hlt e he).le⟩
        have e2 := h a haS p hpS (Finset.le_max' _ _ haS)
        rw [e1, same _ (Finset.filter_subset _ _), ← e2]; ring
      · rw [Finset.filter_insert, ite_eq_right (fun h => (hlt b hbS).not_ge h.2)]
        exact (h a haS b hbS hab).trans (same _ (Finset.filter_subset _ _)).symm
    · rw [Finset.not_nonempty_iff_eq_empty] at hne
      subst hne
      refine ⟨δ, h0, fun a ha b hb _ => ?_⟩
      have h1 : a = m := by simpa using ha
      have h2 : b = m := by simpa using hb
      subst h1; subst h2
      rw [sub_self, Finset.sum_eq_zero]
      intro e he; have := (Finset.mem_filter.1 he).2; linarith [this.1, this.2]

open Classical in
/-- The times of the rows. -/
noncomputable def timesOf (C : ρ → Count) : Finset ℝ := (Finset.univ.image fun r => (C r).since) ∪ Finset.univ.image fun r => (C r).upto

lemma since_mem (r : ρ) : (C r).since ∈ timesOf C := Finset.mem_union_left _ (Finset.mem_image_of_mem _ (Finset.mem_univ r))
lemma upto_mem (r : ρ) : (C r).upto ∈ timesOf C := Finset.mem_union_right _ (Finset.mem_image_of_mem _ (Finset.mem_univ r))

lemma times_nonneg (hC : ∀ r, (C r).Legal) : ∀ s ∈ timesOf C, 0 ≤ s := by
  intro s hs
  rcases Finset.mem_union.1 hs with h | h <;> obtain ⟨r, _, rfl⟩ := Finset.mem_image.1 h
  · exact (hC r).since_nonneg
  · exact (hC r).since_nonneg.trans (hC r).since_lt.le

open Classical in
lemma exists_row_steps (hC : ∀ r, (C r).Legal) (hL : IsMean L) :
    ∃ δ : ℝ → ℝ, (∀ e, 0 ≤ δ e) ∧ ∀ r, (C r).rise L = ∑ e ∈ timesOf C with (C r).since < e ∧ e ≤ (C r).upto, δ e := by
  obtain ⟨δ, h0, h⟩ := exists_steps (timesOf C) (times_nonneg hC) hL
  exact ⟨δ, h0, fun r => h _ (since_mem r) _ (upto_mem r) (hC r).since_lt.le⟩

/-! ## Theorem 19 -/

/-- Sums over the rows' rises are sums over the steps. -/
lemma sum_rises (hC : ∀ r, (C r).Legal) (hL : IsMean L') (b : ρ → ℝ) [DecidablePred fun q : ρ × ℝ => (C q.1).since < q.2 ∧ q.2 ≤ (C q.1).upto]
    (hb : ∀ t, ∑ r, (if (C r).since < t ∧ t ≤ (C r).upto then b r else 0) ≤ 0) : ∑ r, b r * (C r).rise L' ≤ 0 := by
  classical
  obtain ⟨δ, h0, h⟩ := exists_row_steps hC hL
  have e : ∑ r, b r * (C r).rise L' = ∑ t ∈ timesOf C, δ t * ∑ r, if (C r).since < t ∧ t ≤ (C r).upto then b r else 0 := by
    simp only [h, Finset.mul_sum, Finset.sum_filter]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun r _ => ?_
    split_ifs <;> ring
  rw [e]
  refine Finset.sum_nonpos fun t _ => mul_nonpos_of_nonneg_of_nonpos (h0 t) ?_
  convert hb t

/-- **Theorem 19, the ceiling.** From any mean function `L` in hand under which every row with an event has a rise above 0: if `a > 0` and `G ≤ a R` at every time, no mean function is more than
`exp (E (log a - 1) + ∑ w D)` times as likely; `E` is the number of all events, and `∑ w D` the page's `∑ R_k δ_k`. -/
theorem panel_ceiling (hC : ∀ r, (C r).Legal) (hL : IsMean L) (hD : ∀ r, (C r).events ≠ 0 → 0 < (C r).rise L) {a : ℝ} (ha : 0 < a)
    (hG : ∀ t, panelGain C L t ≤ a * panelRisk C t) (hL' : IsMean L') :
    panelLik C L' ≤ panelLik C L * Real.exp ((∑ r, ((C r).events : ℝ)) * (Real.log a - 1) + ∑ r, (C r).weight * (C r).rise L) := by
  classical
  let b : ρ → ℝ := fun r => (C r).events / (C r).rise L / a - (C r).weight
  have row : ∀ r, (C r).chance L' ≤ (C r).chance L *
      Real.exp ((C r).events * (Real.log a - 1) + (C r).weight * (C r).rise L + b r * (C r).rise L') := fun r => by
    have w0 := (hC r).weight_pos
    have x0 := rise_nonneg (hC r) hL'
    have key : (C r).rise L' ^ (C r).events ≤ (C r).rise L ^ (C r).events * Real.exp ((C r).events * (Real.log a - 1) + (C r).events / (C r).rise L / a * (C r).rise L') := by
      by_cases hm : (C r).events = 0
      · simp [hm]
      have d0 := hD r hm
      have h1 := Real.add_one_le_exp ((C r).rise L' / ((C r).rise L * a) - 1)
      have h2 : (C r).rise L' ≤ (C r).rise L * Real.exp (Real.log a - 1 + (C r).rise L' / ((C r).rise L * a)) := by
        have e : Real.exp (Real.log a - 1 + (C r).rise L' / ((C r).rise L * a)) = a * Real.exp ((C r).rise L' / ((C r).rise L * a) - 1) := by
          rw [show Real.log a - 1 + (C r).rise L' / ((C r).rise L * a) = Real.log a + ((C r).rise L' / ((C r).rise L * a) - 1) by ring, Real.exp_add, Real.exp_log ha]
        rw [e, ← mul_assoc]
        have : (C r).rise L * a * ((C r).rise L' / ((C r).rise L * a)) = (C r).rise L' := by field_simp
        calc (C r).rise L' = (C r).rise L * a * ((C r).rise L' / ((C r).rise L * a)) := this.symm
          _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) (mul_pos d0 ha).le
      refine (pow_le_pow_left₀ x0 h2 _).trans (le_of_eq ?_)
      rw [mul_pow, ← Real.exp_natCast_mul]
      congr 2; field_simp
    rw [Count.chance, Count.chance, mul_pow, mul_pow]
    rw [div_mul_eq_mul_div, div_le_div_iff_of_pos_right (Nat.cast_pos.2 (Nat.factorial_pos _))]
    calc Real.exp (-((C r).weight * (C r).rise L')) * ((C r).weight ^ (C r).events * (C r).rise L' ^ (C r).events)
        ≤ Real.exp (-((C r).weight * (C r).rise L')) * ((C r).weight ^ (C r).events * ((C r).rise L ^ (C r).events *
          Real.exp ((C r).events * (Real.log a - 1) + (C r).events / (C r).rise L / a * (C r).rise L'))) := by gcongr
      _ = Real.exp (-((C r).weight * (C r).rise L)) * ((C r).weight ^ (C r).events * (C r).rise L ^ (C r).events) *
          Real.exp ((C r).events * (Real.log a - 1) + (C r).weight * (C r).rise L + b r * (C r).rise L') := by
        have : Real.exp (-((C r).weight * (C r).rise L')) * Real.exp ((C r).events * (Real.log a - 1) + (C r).events / (C r).rise L / a * (C r).rise L') =
            Real.exp (-((C r).weight * (C r).rise L)) * Real.exp ((C r).events * (Real.log a - 1) + (C r).weight * (C r).rise L + b r * (C r).rise L') := by
          rw [← Real.exp_add, ← Real.exp_add]; congr 1; simp only [b]; ring
        linear_combination ((C r).weight ^ (C r).events * (C r).rise L ^ (C r).events) * this
  have hb : ∑ r, b r * (C r).rise L' ≤ 0 := by
    refine sum_rises hC hL' b fun t => ?_
    have := hG t
    have e : ∑ r, (if (C r).since < t ∧ t ≤ (C r).upto then b r else 0) = panelGain C L t / a - panelRisk C t := by
      rw [panelGain, panelRisk, Finset.sum_div, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun r _ => ?_
      split_ifs <;> simp [b]
    rw [e, sub_nonpos, div_le_iff₀ ha]; linarith
  calc panelLik C L' ≤ ∏ r, (C r).chance L * Real.exp ((C r).events * (Real.log a - 1) + (C r).weight * (C r).rise L + b r * (C r).rise L') :=
        Finset.prod_le_prod₀ (fun r _ => chance_nonneg' (hC r) hL') fun r _ => row r
    _ = panelLik C L * Real.exp ((∑ r, ((C r).events : ℝ)) * (Real.log a - 1) + ∑ r, (C r).weight * (C r).rise L + ∑ r, b r * (C r).rise L') := by
        rw [Finset.prod_mul_distrib, ← Real.exp_sum, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.sum_mul]; rfl
    _ ≤ _ := mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by linarith)) (Finset.prod_nonneg fun r _ => chance_nonneg' (hC r) hL)

/-- With `a = 1`: a mean function with `G ≤ R` at every time, which expects as many events as there were, is a best one. -/
theorem panel_best_of_gain (hC : ∀ r, (C r).Legal) (hL : IsMean L) (hD : ∀ r, (C r).events ≠ 0 → 0 < (C r).rise L)
    (hG : ∀ t, panelGain C L t ≤ panelRisk C t) (hE : ∑ r, (C r).weight * (C r).rise L = ∑ r, ((C r).events : ℝ)) : PanelBest C L := by
  refine ⟨hL, fun L' hL' => ?_⟩
  have := panel_ceiling hC hL hD one_pos (by simpa using hG) hL'
  rw [hE, Real.log_one] at this
  simpa using this

/-! ## Theorem 18 -/

/-- **With no events the mean function 0 is a best one.** -/
theorem zero_panelBest (hC : ∀ r, (C r).Legal) (h : ∀ r, (C r).events = 0) : PanelBest C fun _ => 0 := by
  have h0 : IsMean fun _ : ℝ => (0 : ℝ) := ⟨rfl, fun _ _ _ _ _ => le_rfl⟩
  refine ⟨h0, fun L' hL' => Finset.prod_le_prod₀ (fun r _ => chance_nonneg' (hC r) hL') fun r _ => ?_⟩
  have : (C r).chance (fun _ => 0) = 1 := by simp [Count.chance, Count.rise, h r]
  rw [this]; exact chance_le_one (hC r) hL'

/-- **There is no lower peak**: from any mean function that is less likely than another, every step towards that one makes the rows more likely. -/
theorem panel_no_lower_peak (hC : ∀ r, (C r).Legal) (hL : IsMean L) (hL' : IsMean L') (h : panelLik C L < panelLik C L') {t : ℝ} (h0 : 0 < t) (h1 : t ≤ 1) :
    panelLik C L < panelLik C fun x => (1 - t) * L x + t * L' x := by
  have p' : 0 < panelLik C L' := (Finset.prod_nonneg fun r _ => chance_nonneg' (hC r) hL).trans_lt h
  have rs : ∀ r, (C r).rise (fun x => (1 - t) * L x + t * L' x) = (1 - t) * (C r).rise L + t * (C r).rise L' := fun r => by simp only [Count.rise]; ring
  have t1 : 0 ≤ 1 - t := sub_nonneg.2 h1
  by_cases p : 0 < panelLik C L
  · -- the likelihood of the mix is at least the weighted geometric mean
    have row : ∀ r, (C r).chance L ^ (1 - t) * (C r).chance L' ^ t ≤ (C r).chance fun x => (1 - t) * L x + t * L' x := fun r => by
      have w0 := (hC r).weight_pos.le
      have x0 := mul_nonneg w0 (rise_nonneg (hC r) hL)
      have y0 := mul_nonneg w0 (rise_nonneg (hC r) hL')
      have f0 : (0 : ℝ) < (C r).events.factorial := Nat.cast_pos.2 (Nat.factorial_pos _)
      have am := Real.geom_mean_le_arith_mean2_weighted t1 h0.le x0 y0 (by ring)
      have e : ∀ x : ℝ, 0 ≤ x → ∀ s : ℝ, (Real.exp (-x) * x ^ (C r).events / (C r).events.factorial) ^ s =
          Real.exp (-(s * x)) * (x ^ s) ^ (C r).events / ((C r).events.factorial : ℝ) ^ s := fun x hx s => by
        rw [Real.div_rpow (by positivity) f0.le, Real.mul_rpow (Real.exp_pos _).le (by positivity), ← Real.exp_mul, ← Real.rpow_natCast, ← Real.rpow_mul hx,
          ← Real.rpow_natCast, ← Real.rpow_mul hx, mul_comm ((C r).events : ℝ) s]
        congr 3; ring
      rw [Count.chance, Count.chance, Count.chance, e _ x0, e _ y0, rs]
      have ff : ((C r).events.factorial : ℝ) ^ (1 - t) * ((C r).events.factorial : ℝ) ^ t = (C r).events.factorial := by
        rw [← Real.rpow_add f0]; simp
      rw [div_mul_div_comm, ff, div_le_div_iff_of_pos_right f0]
      calc _ = Real.exp (-((C r).weight * ((1 - t) * (C r).rise L + t * (C r).rise L'))) *
            (((C r).weight * (C r).rise L) ^ (1 - t) * ((C r).weight * (C r).rise L') ^ t) ^ (C r).events := by
              rw [mul_pow, show -((C r).weight * ((1 - t) * (C r).rise L + t * (C r).rise L')) = -((1 - t) * ((C r).weight * (C r).rise L)) + -(t * ((C r).weight * (C r).rise L')) by ring,
                Real.exp_add]; ring
        _ ≤ _ := by
          refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (am.trans (le_of_eq (by ring))) _) (Real.exp_pos _).le
    have c0 : ∀ r, 0 ≤ (C r).chance L := fun r => chance_nonneg' (hC r) hL
    have c0' : ∀ r, 0 ≤ (C r).chance L' := fun r => chance_nonneg' (hC r) hL'
    have all := Finset.prod_le_prod₀ (s := Finset.univ) (fun r _ => mul_nonneg (Real.rpow_nonneg (c0 r) (1 - t)) (Real.rpow_nonneg (c0' r) t)) fun r _ => row r
    rw [Finset.prod_mul_distrib, Real.finsetProd_rpow _ _ fun r _ => c0 r, Real.finsetProd_rpow _ _ fun r _ => c0' r] at all
    refine lt_of_lt_of_le ?_ all
    change panelLik C L < panelLik C L ^ (1 - t) * panelLik C L' ^ t
    calc panelLik C L = panelLik C L ^ (1 - t) * panelLik C L ^ t := by rw [← Real.rpow_add p]; simp
      _ < _ := mul_lt_mul_of_pos_left (Real.rpow_lt_rpow p.le h h0) (Real.rpow_pos_of_pos p _)
  · have e : panelLik C L = 0 := le_antisymm (not_lt.1 p) (Finset.prod_nonneg fun r _ => chance_nonneg' (hC r) hL)
    rw [e]
    refine Finset.prod_pos fun r _ => chance_pos' (hC r) ?_
    have pr : 0 < (C r).chance L' := lt_of_le_of_ne (chance_nonneg' (hC r) hL') fun e' => p'.ne' (Finset.prod_eq_zero (Finset.mem_univ r) e'.symm)
    rcases events_or_rise (hC r) hL' pr with h2 | h2
    · exact Or.inl h2
    · right; rw [rs]; exact add_pos_of_nonneg_of_pos (mul_nonneg t1 (rise_nonneg (hC r) hL)) (mul_pos h0 h2)

open Classical in
/-- The mean function with the steps `δ` at the times of the rows. -/
noncomputable def ofSteps (C : ρ → Count) (δ : timesOf C → ℝ) (t : ℝ) : ℝ := ∑ e : timesOf C, if 0 < (e : ℝ) ∧ (e : ℝ) ≤ t then δ e else 0

lemma isMean_ofSteps {δ : timesOf C → ℝ} (h : ∀ e, 0 ≤ δ e) : IsMean (ofSteps C δ) := by
  refine ⟨Finset.sum_eq_zero fun e _ => ite_eq_right fun h => (h.1.trans_le h.2).false, fun s _ t _ hst => Finset.sum_le_sum fun e _ => ?_⟩
  by_cases h1 : 0 < (e : ℝ) ∧ (e : ℝ) ≤ s
  · rw [ite_eq_left h1, ite_eq_left ⟨h1.1, h1.2.trans hst⟩]
  · rw [ite_eq_right h1]; split_ifs <;> [exact h e; exact le_rfl]

open Classical in
lemma rise_ofSteps (hC : ∀ r, (C r).Legal) (δ : timesOf C → ℝ) (r : ρ) :
    (C r).rise (ofSteps C δ) = ∑ e : timesOf C, if (C r).since < (e : ℝ) ∧ (e : ℝ) ≤ (C r).upto then δ e else 0 := by
  rw [Count.rise, ofSteps, ofSteps, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun e _ => ?_
  have a := (hC r).since_nonneg
  have b := (hC r).since_lt
  by_cases h1 : (e : ℝ) ≤ (C r).since
  · by_cases h2 : 0 < (e : ℝ) <;> simp [h1, h2, h1.not_gt, h1.trans b.le]
  · have h2 : 0 < (e : ℝ) := a.trans_lt (not_le.1 h1)
    simp [h1, h2, not_le.1 h1]

/-- **Theorem 18.** There is always a best mean function. -/
theorem exists_panelBest (hC : ∀ r, (C r).Legal) : ∃ L, PanelBest C L := by
  classical
  let F : (timesOf C → ℝ) → ℝ := fun δ => panelLik C (ofSteps C δ)
  -- with a step of 1 at every time every row has a chance
  have one : IsMean (ofSteps C fun _ => 1) := isMean_ofSteps fun _ => zero_le_one
  have c0 : 0 < F fun _ => 1 := Finset.prod_pos fun r _ => chance_pos' (hC r) (Or.inr (by
    rw [rise_ofSteps hC]
    refine Finset.sum_pos' (fun e _ => by split_ifs <;> norm_num) ⟨⟨_, upto_mem r⟩, Finset.mem_univ _, ?_⟩
    simp [(hC r).since_lt]))
  -- a row with a large rise is less likely than that
  have far : ∀ r, ∃ K : ℝ, ∀ x, K < x → Real.exp (-((C r).weight * x)) * ((C r).weight * x) ^ (C r).events / (C r).events.factorial < F fun _ => 1 := fun r => by
    have h1 := Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero (C r).events
    have h2 : Tendsto (fun x : ℝ => (C r).weight * x) atTop atTop := tendsto_id.const_mul_atTop (hC r).weight_pos
    have h3 := (h1.comp h2).div_const ((C r).events.factorial : ℝ)
    rw [zero_div] at h3
    obtain ⟨K, hK⟩ := (h3.eventually_lt_const c0).exists_forall_of_atTop
    refine ⟨K, fun x hx => ?_⟩
    have := hK x hx.le
    simp only [Function.comp_apply] at this
    rwa [mul_comm (Real.exp _)]
  choose K hK using far
  obtain ⟨M, hM⟩ : ∃ M : ℝ, ∀ r, K r ≤ M := by
    obtain ⟨M, hM⟩ := (Set.finite_range K).bddAbove; exact ⟨M, fun r => hM (mem_range_self r)⟩
  set M' := max M 1 with hM'
  -- the highest among steps up to `M'`
  have hcomp : IsCompact (Set.pi univ fun _ : timesOf C => Icc (0 : ℝ) M') := isCompact_univ_pi fun _ => isCompact_Icc
  have hcont : Continuous F := by
    refine continuous_finsetProd _ fun r _ => ?_
    simp only [Count.chance, rise_ofSteps hC]
    have : Continuous fun δ : timesOf C → ℝ => ∑ e : timesOf C, if (C r).since < (e : ℝ) ∧ (e : ℝ) ≤ (C r).upto then δ e else 0 :=
      continuous_finsetSum _ fun e _ => by split_ifs <;> fun_prop
    fun_prop
  have hin : (fun _ => (1 : ℝ)) ∈ Set.pi univ fun _ : timesOf C => Icc (0 : ℝ) M' := fun _ _ => ⟨zero_le_one, le_max_right _ _⟩
  obtain ⟨δ, hδ, hmax⟩ := hcomp.exists_isMaxOn ⟨_, hin⟩ hcont.continuousOn
  refine ⟨ofSteps C δ, isMean_ofSteps fun e => (hδ e trivial).1, fun L' hL' => ?_⟩
  obtain ⟨d, d0, hd⟩ := exists_row_steps hC hL'
  by_cases big : ∃ r, M' < (C r).rise L'
  · -- one row alone makes `L'` too unlikely
    obtain ⟨r, hr⟩ := big
    have h1 : (C r).chance L' < F fun _ => 1 := hK r _ ((hM r).trans_lt ((le_max_left _ _).trans_lt hr))
    refine le_trans ?_ (h1.le.trans (hmax hin))
    calc panelLik C L' = (C r).chance L' * ∏ s ∈ Finset.univ.erase r, (C s).chance L' := (Finset.mul_prod_erase _ _ (Finset.mem_univ r)).symm
      _ ≤ (C r).chance L' * 1 := mul_le_mul_of_nonneg_left (Finset.prod_le_one₀ (fun s _ => chance_nonneg' (hC s) hL') fun s _ => chance_le_one (hC s) hL') (chance_nonneg' (hC r) hL')
      _ = _ := mul_one _
  · push Not at big
    -- the steps of `L'`, those in no row left out
    let q : timesOf C → ℝ := fun e => if ∃ r, (C r).since < (e : ℝ) ∧ (e : ℝ) ≤ (C r).upto then d e else 0
    have same : ∀ r, (C r).rise (ofSteps C q) = (C r).rise L' := fun r => by
      rw [rise_ofSteps hC, hd r, Finset.sum_filter, ← Finset.sum_coe_sort (timesOf C)]
      refine Finset.sum_congr rfl fun e _ => ?_
      by_cases h : (C r).since < (e : ℝ) ∧ (e : ℝ) ≤ (C r).upto
      · rw [ite_eq_left h, ite_eq_left h]; exact ite_eq_left ⟨r, h⟩
      · rw [ite_eq_right h, ite_eq_right h]
    have hq : q ∈ Set.pi univ fun _ : timesOf C => Icc (0 : ℝ) M' := fun e _ => by
      by_cases h : ∃ r, (C r).since < (e : ℝ) ∧ (e : ℝ) ≤ (C r).upto
      · have e1 : q e = d e := ite_eq_left h
        obtain ⟨r, hr⟩ := h
        refine ⟨e1 ▸ d0 e, e1 ▸ le_trans ?_ (big r)⟩
        rw [hd r]
        exact Finset.single_le_sum (fun s _ => d0 s) (Finset.mem_filter.2 ⟨e.2, hr⟩)
      · have e1 : q e = 0 := ite_eq_right h
        rw [e1]; exact ⟨le_rfl, zero_le_one.trans (le_max_right _ _)⟩
    have : panelLik C L' = F q := Finset.prod_congr rfl fun r _ => by simp only [Count.chance, same r]
    rw [this]; exact hmax hq

/-! ## Theorem 21 -/

/-- The first-order condition of the isotonic regression: no direction that keeps the order wherever `L` is level gains anything. -/
lemma isotonic_first_order (hC : ∀ r, (C r).Legal) (h : IsIsotonic C L) (η : ℝ → ℝ)
    (hη : ∀ r s, (C r).upto ≤ (C s).upto → L (C r).upto = L (C s).upto → η (C r).upto ≤ η (C s).upto) :
    ∑ r, ((C r).events - (C r).weight * L (C r).upto) * η (C r).upto ≤ 0 := by
  by_contra hc
  rw [not_le] at hc
  set A := ∑ r, ((C r).events - (C r).weight * L (C r).upto) * η (C r).upto with hA
  set V := ∑ r, (C r).weight * η (C r).upto ^ 2 with hV
  -- a small step in the direction keeps the order
  have ord : ∀ᶠ ε in 𝓝[>] (0 : ℝ), ∀ r s, (C r).upto ≤ (C s).upto → L (C r).upto + ε * η (C r).upto ≤ L (C s).upto + ε * η (C s).upto := by
    rw [eventually_all]; intro r
    rw [eventually_all]; intro s
    by_cases hrs : (C r).upto ≤ (C s).upto
    · rcases (h.1 (mem_range_self r) (mem_range_self s) hrs).eq_or_lt with e | hlt
      · filter_upwards [self_mem_nhdsWithin] with ε hε _
        have := mul_le_mul_of_nonneg_left (hη r s hrs e) (le_of_lt (mem_Ioi.1 hε))
        linarith
      · have t1 : Tendsto (fun ε : ℝ => (L (C s).upto + ε * η (C s).upto) - (L (C r).upto + ε * η (C r).upto)) (𝓝 0) (𝓝 (L (C s).upto - L (C r).upto)) := by
          have : Continuous fun ε : ℝ => (L (C s).upto + ε * η (C s).upto) - (L (C r).upto + ε * η (C r).upto) := by fun_prop
          simpa using this.tendsto 0
        filter_upwards [(t1.mono_left nhdsWithin_le_nhds).eventually_const_lt (sub_pos.2 hlt)] with ε hε _
        linarith
    · exact Eventually.of_forall fun ε h => absurd h hrs
  -- and is better, if small enough
  have better : ∀ᶠ ε in 𝓝[>] (0 : ℝ), ε * V < 2 * A := by
    have : Tendsto (fun ε : ℝ => ε * V) (𝓝 0) (𝓝 0) := by
      have c : Continuous fun ε : ℝ => ε * V := by fun_prop
      simpa using c.tendsto 0
    exact (this.mono_left nhdsWithin_le_nhds).eventually_lt_const (by linarith)
  obtain ⟨ε, h1, h2, h3⟩ := (ord.and (better.and self_mem_nhdsWithin)).exists
  have h3 : 0 < ε := h3
  have := h.2 (fun t => L t + ε * η t) (by rintro _ ⟨r, rfl⟩ _ ⟨s, rfl⟩ hrs; exact h1 r s hrs)
  have e : ∑ r, (C r).weight * ((C r).events / (C r).weight - (L (C r).upto + ε * η (C r).upto)) ^ 2 =
      ∑ r, (C r).weight * ((C r).events / (C r).weight - L (C r).upto) ^ 2 - 2 * ε * A + ε ^ 2 * V := by
    rw [hA, hV, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun r _ => ?_
    have := (hC r).weight_pos.ne'
    field_simp; ring
  rw [e] at this
  nlinarith

/-- **Theorem 21.** For the pseudo-likelihood (every row from time 0) the isotonic regression of the mean counts is a best mean function. -/
theorem isotonic_panelBest (hC : ∀ r, (C r).Legal) (hz : ∀ r, (C r).since = 0) (hL : IsMean L) (h : IsIsotonic C L) : PanelBest C L := by
  classical
  have rise : ∀ {M : ℝ → ℝ}, IsMean M → ∀ r, (C r).rise M = M (C r).upto := fun hM r => by rw [Count.rise, hz r, hM.zero, sub_zero]
  have nn : ∀ {M : ℝ → ℝ}, IsMean M → ∀ r, 0 ≤ M (C r).upto := fun hM r => rise hM r ▸ rise_nonneg (hC r) hM
  -- where the regression is 0 there were no events
  have ev : ∀ r, L (C r).upto = 0 → (C r).events = 0 := by
    have := isotonic_first_order hC h (fun t => if L t = 0 then 1 else 0) fun r s _ e => by simp only [e]; exact le_rfl
    have e : ∀ r, ((C r).events - (C r).weight * L (C r).upto) * (if L (C r).upto = 0 then 1 else 0) = if L (C r).upto = 0 then ((C r).events : ℝ) else 0 := fun r => by
      split_ifs with h0 <;> simp [h0]
    simp only [e] at this
    have z := (Finset.sum_eq_zero_iff_of_nonneg fun r _ => by split_ifs <;> positivity).1 (le_antisymm this (Finset.sum_nonneg fun r _ => by split_ifs <;> positivity))
    intro r h0
    have := z r (Finset.mem_univ r)
    rw [ite_eq_left h0] at this
    exact_mod_cast this
  refine ⟨hL, fun L' hL' => ?_⟩
  let η : ℝ → ℝ := fun t => if L t = 0 then 0 else L' t / L t - 1
  have fo := isotonic_first_order hC h η fun r s hrs e => by
    simp only [η, e]
    split_ifs with h0
    · exact le_rfl
    · have : 0 < L (C s).upto := lt_of_le_of_ne (nn hL s) (Ne.symm h0)
      have m := hL'.mono (mem_Ici.2 ((hC r).since_nonneg.trans (hC r).since_lt.le)) (mem_Ici.2 ((hC s).since_nonneg.trans (hC s).since_lt.le)) hrs
      gcongr
  have row : ∀ r, (C r).chance L' ≤ (C r).chance L * Real.exp (((C r).events - (C r).weight * L (C r).upto) * η (C r).upto) := fun r => by
    have w0 := (hC r).weight_pos
    have x0 := nn hL' r
    rw [Count.chance, Count.chance, rise hL, rise hL']
    by_cases h0 : L (C r).upto = 0
    · simp only [ev r h0, h0, η, ite_true]; simp; positivity
    · have l0 : 0 < L (C r).upto := lt_of_le_of_ne (nn hL r) (Ne.symm h0)
      have hη : η (C r).upto = L' (C r).upto / L (C r).upto - 1 := ite_eq_right h0
      set y := η (C r).upto with hy
      have e1 : L' (C r).upto = L (C r).upto * (y + 1) := by rw [hη]; field_simp; ring
      have y1 : 0 ≤ y + 1 := by rw [hη]; have := div_nonneg x0 l0.le; linarith
      have pw : (y + 1) ^ (C r).events ≤ Real.exp ((C r).events * y) := by
        rw [Real.exp_natCast_mul]; exact pow_le_pow_left₀ y1 (Real.add_one_le_exp y) _
      rw [e1, div_mul_eq_mul_div, div_le_div_iff_of_pos_right (Nat.cast_pos.2 (Nat.factorial_pos _))]
      calc Real.exp (-((C r).weight * (L (C r).upto * (y + 1)))) * ((C r).weight * (L (C r).upto * (y + 1))) ^ (C r).events
          = Real.exp (-((C r).weight * (L (C r).upto * (y + 1)))) * (((C r).weight * L (C r).upto) ^ (C r).events * (y + 1) ^ (C r).events) := by rw [← mul_pow]; ring_nf
        _ ≤ Real.exp (-((C r).weight * (L (C r).upto * (y + 1)))) * (((C r).weight * L (C r).upto) ^ (C r).events * Real.exp ((C r).events * y)) := by gcongr
        _ = _ := by
          have : Real.exp (-((C r).weight * (L (C r).upto * (y + 1)))) * Real.exp ((C r).events * y) =
              Real.exp (-((C r).weight * L (C r).upto)) * Real.exp (((C r).events - (C r).weight * L (C r).upto) * y) := by
            rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
          linear_combination (((C r).weight * L (C r).upto) ^ (C r).events) * this
  calc panelLik C L' ≤ ∏ r, (C r).chance L * Real.exp (((C r).events - (C r).weight * L (C r).upto) * η (C r).upto) :=
        Finset.prod_le_prod₀ (fun r _ => chance_nonneg' (hC r) hL') fun r _ => row r
    _ = panelLik C L * Real.exp (∑ r, ((C r).events - (C r).weight * L (C r).upto) * η (C r).upto) := by rw [Finset.prod_mul_distrib, ← Real.exp_sum]; rfl
    _ ≤ panelLik C L * 1 := mul_le_mul_of_nonneg_left (Real.exp_le_one_iff.2 fo) (Finset.prod_nonneg fun r _ => chance_nonneg' (hC r) hL)
    _ = _ := mul_one _

end Surpyval.NP

#print axioms Surpyval.NP.exists_panelBest
#print axioms Surpyval.NP.panel_no_lower_peak
#print axioms Surpyval.NP.zero_panelBest
#print axioms Surpyval.NP.panel_ceiling
#print axioms Surpyval.NP.panel_best_of_gain
#print axioms Surpyval.NP.isotonic_panelBest
