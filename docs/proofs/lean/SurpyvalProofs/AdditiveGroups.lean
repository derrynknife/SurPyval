import SurpyvalProofs.AdditiveBestExists

/-!
# Additive hazards in groups: when a Weibull or a Gumbel has a highest point

Theorem A4 of `docs/proofs/additive_distributional.rst` (`additive_best_in_groups`): each unit has at most one covariate that is not 0, and that one above 0. The units with the covariate `j` are group `j`, the others group 0. The page's cases are here
`row_rises` (a group whose coefficient is not below 0), `group_falls` (one whose coefficient is), and the two failures of group 0.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveGroups

open Surpyval.AdditiveDefinitions Surpyval.AdditiveNoLimit Surpyval.AdditiveCompact Surpyval.AdditiveBalance Surpyval.AdditiveBestExists

variable {ι : Type*} [Fintype ι] {p : ℕ} {D : AddData ι p} {L : Law} {y1 : ℝ}

/-- `v` of the page: the log of the baseline's cumulative hazard at the age of unit `i`. -/
noncomputable def vAt (D : AddData ι p) (L : Law) (y1 : ℝ) (θ : ℝ × ℝ) (i : ι) : ℝ := θ.1 + exp θ.2 * (L.y (D.x i) - y1)

omit [Fintype ι] in
lemma zBase_exp (hL : IsExp L) (θ : ℝ × ℝ) (i : ι) : (zBase L y1 θ).haz (D.x i) = exp θ.2 * exp (vAt D L y1 θ i) * L.J (D.x i) ∧ (zBase L y1 θ).cum (D.x i) = exp (vAt D L y1 θ i) := by
  have hg : ∀ z, L.g z = exp z := by rcases hL with rfl | rfl <;> exact fun _ => rfl
  have hG : ∀ z, L.G z = exp z := by rcases hL with rfl | rfl <;> exact fun _ => rfl
  rw [(zBase_eq L y1 θ _).1, (zBase_eq L y1 θ _).2, hg, hG]; exact ⟨rfl, rfl⟩

omit [Fintype ι] in
lemma log_haz (hL : IsExp L) (hD : D.Legal) (θ : ℝ × ℝ) (i : ι) : log ((zBase L y1 θ).haz (D.x i)) = θ.2 + vAt D L y1 θ i + log (L.J (D.x i)) := by
  rw [(zBase_exp hL θ i).1, log_mul (by positivity) (L.J_pos (hD.x_pos i)).ne', log_mul (exp_ne_zero _) (exp_ne_zero _), log_exp, log_exp]

omit [Fintype ι] in
/-- Any row: at most a constant and the log of the baseline's hazard, where that is above 0. -/
lemma row_any (hL : IsExp L) (hD : D.Legal) (i : ι) : ∃ c, 0 ≤ c ∧ ∀ θ β, D.Finite (zBase L y1 θ) β → part D (zBase L y1 θ) β i ≤ c + D.n i * max (θ.2 + vAt D L y1 θ i + log (L.J (D.x i))) 0 := by
  obtain ⟨c, hc⟩ := failure_half (hD.x_pos i)
  have hn := (hD.n_pos i).le
  refine ⟨D.n i * |c|, mul_nonneg hn (abs_nonneg _), fun θ β hf => ?_⟩
  have h0 := mul_nonneg hn (hf.1 i).2
  have h1 : 0 ≤ D.n i * max (θ.2 + vAt D L y1 θ i + log (L.J (D.x i))) 0 := mul_nonneg hn (le_max_right _ _)
  have h2 := mul_nonneg hn (abs_nonneg c)
  by_cases hi : i ∈ D.failed
  · have h3 := hc ((zBase L y1 θ).haz (D.x i)) ((zBase L y1 θ).cum (D.x i)) (β ⬝ᵥ D.z i) (L.base_haz_pos _ (exp_pos θ.2) (hD.x_pos i)) (L.base_cum_pos _ _ _).le (hf.2 i hi) (hf.1 i).2
    rw [log_haz hL hD] at h3
    rw [part_failed hi]
    have h4 := mul_le_mul_of_nonneg_left (h3.trans (add_le_add (le_abs_self c) le_rfl)) hn
    unfold AddData.haz AddData.cum at *; linarith
  · have : part D (zBase L y1 θ) β i = -(D.n i * D.cum (zBase L y1 θ) β i) := by simp [part, hi]
    rw [this]; linarith

omit [Fintype ι] in
/-- A row whose coefficients add to its hazard, or leave it as it is: with `s ≥ 1` at most a constant and the log of `s`. -/
lemma row_rises (hL : IsExp L) (hD : D.Legal) (i : ι) : ∃ c, 0 ≤ c ∧ ∀ θ β, D.Finite (zBase L y1 θ) β → 0 ≤ θ.2 → 0 ≤ β ⬝ᵥ D.z i → part D (zBase L y1 θ) β i ≤ c + D.n i * θ.2 := by
  have hn := (hD.n_pos i).le
  have hJ := L.J_pos (hD.x_pos i)
  have hx := hD.x_pos i
  set m := min (1 / L.J (D.x i)) (D.x i) with hm
  have hm0 : 0 < m := lt_min (by positivity) hx
  refine ⟨D.n i * |log m|, mul_nonneg hn (abs_nonneg _), fun θ β hf hσ he => ?_⟩
  have h0 := mul_nonneg hn (hf.1 i).2
  have h2 := mul_nonneg hn (abs_nonneg (log m))
  by_cases hi : i ∈ D.failed
  · rw [part_failed hi]
    have h3 := hf.2 i hi
    set e := β ⬝ᵥ D.z i with hedef
    set u := exp (vAt D L y1 θ i) with hu
    have hu0 : 0 < u := exp_pos _
    have e1 : D.haz (zBase L y1 θ) β i = exp θ.2 * u * L.J (D.x i) + e := by unfold AddData.haz; rw [(zBase_exp hL θ i).1]
    have e2 : D.cum (zBase L y1 θ) β i = u + D.x i * e := by unfold AddData.cum; rw [(zBase_exp hL θ i).2]
    have hq : 0 < L.J (D.x i) * u + e := by positivity
    have h4 : log (D.haz (zBase L y1 θ) β i) ≤ θ.2 + log (L.J (D.x i) * u + e) := by
      have e3 : θ.2 + log (L.J (D.x i) * u + e) = log (exp θ.2 * (L.J (D.x i) * u + e)) := by rw [log_mul (exp_ne_zero _) hq.ne', log_exp]
      rw [e3]
      refine log_le_log h3 ?_
      rw [e1]
      have := mul_le_mul_of_nonneg_right (one_le_exp hσ) he
      linarith
    have h5 := log_le_sub_one_of_pos (mul_pos hm0 hq)
    rw [log_mul hm0.ne' hq.ne'] at h5
    have h6 : m * (L.J (D.x i) * u + e) ≤ u + D.x i * e := by
      have a1 : m * (L.J (D.x i) * u) ≤ u := by
        have := mul_le_mul_of_nonneg_right (min_le_left (1 / L.J (D.x i)) (D.x i)) (mul_pos hJ hu0).le
        rwa [show 1 / L.J (D.x i) * (L.J (D.x i) * u) = u by field_simp] at this
      have a2 := mul_le_mul_of_nonneg_right (min_le_right (1 / L.J (D.x i)) (D.x i)) he
      rw [mul_add]; linarith
    have h7 := neg_abs_le (log m)
    have h8 : log (D.haz (zBase L y1 θ) β i) - D.cum (zBase L y1 θ) β i ≤ |log m| + θ.2 := by rw [e2]; linarith
    have := mul_le_mul_of_nonneg_left h8 hn
    linarith
  · have : part D (zBase L y1 θ) β i = -(D.n i * D.cum (zBase L y1 θ) β i) := by simp [part, hi]
    rw [this]
    have := mul_nonneg hn hσ; linarith

omit [Fintype ι] in
/-- A group with units seen at two ages at least, whose coefficient takes from their hazards: for large `s` at most a constant and logs of `s`. The support at its first age holds the coefficient back, so that a unit seen later keeps half of its cumulative hazard. -/
lemma group_falls (hL : IsExp L) (hD : D.Legal) {T : Finset ι} {ζ : ι → ℝ} (hζ : ∀ i ∈ T, 0 < ζ i) (htwo : ∃ i ∈ T, ∃ k ∈ T, D.x i ≠ D.x k) :
    ∃ c σ0, 0 ≤ c ∧ 0 ≤ σ0 ∧ ∀ θ β t, D.Finite (zBase L y1 θ) β → σ0 ≤ θ.2 → t ≤ 0 → (∀ i ∈ T, β ⬝ᵥ D.z i = t * ζ i) → ∑ i ∈ T, part D (zBase L y1 θ) β i ≤ c + c * θ.2 := by
  classical
  obtain ⟨i1, hi1, i2, hi2, hne⟩ := htwo
  obtain ⟨k, hk, hkmin⟩ := Finset.exists_min_image T D.x ⟨i1, hi1⟩
  obtain ⟨l, hl, hkl⟩ : ∃ l ∈ T, D.x k < D.x l := by
    rcases (hkmin i1 hi1).eq_or_lt with h | h
    · exact ⟨i2, hi2, lt_of_le_of_ne (hkmin i2 hi2) (h ▸ hne)⟩
    · exact ⟨i1, hi1, h⟩
  have hxk := hD.x_pos k
  set r : ι → ℝ := fun i => D.x i * ζ i / (D.x k * ζ k) with hr
  have hev : ∀ᶠ σ : ℝ in atTop, ∀ i ∈ T, D.x k < D.x i → 2 * r i ≤ exp σ * (L.y (D.x i) - L.y (D.x k)) := by
    rw [Filter.eventually_all_finset]
    intro i _
    by_cases h : D.x k < D.x i
    · filter_upwards [(tendsto_exp_atTop.atTop_mul_const (sub_pos.2 (L.y_lt hxk h))).eventually_ge_atTop (2 * r i)] with σ hσ _ using hσ
    · exact Eventually.of_forall fun σ h' => absurd h' h
  obtain ⟨σ0, hσ0⟩ := eventually_atTop.1 hev
  -- constants
  obtain ⟨c1, hc1⟩ := line_exp 1 (κ := 1 / 4) zero_le_one (by norm_num)
  have hc1' : 0 ≤ |c1| := abs_nonneg _
  set N := ∑ i ∈ T, D.n i with hN
  have hN0 : 0 ≤ N := Finset.sum_nonneg fun i _ => (hD.n_pos i).le
  have hnl := hD.n_pos l
  obtain ⟨c2, hc2⟩ := line_exp N (κ := D.n l / 4) hN0 (by positivity)
  set c3 := ∑ i ∈ T, D.n i * (|c1| + |log (L.J (D.x i))|) with hc3
  have hc30 : 0 ≤ c3 := Finset.sum_nonneg fun i _ => mul_nonneg (hD.n_pos i).le (by positivity)
  refine ⟨N + c3 + |c2|, max σ0 0, by positivity, le_max_right _ _, fun θ β t hf hσ ht hβ => ?_⟩
  have hσ' : 0 ≤ θ.2 := (le_max_right _ _).trans hσ
  set v := vAt D L y1 θ with hv
  have hcum : ∀ i ∈ T, D.cum (zBase L y1 θ) β i = exp (v i) + D.x i * (t * ζ i) := fun i hi => by unfold AddData.cum; rw [(zBase_exp hL θ i).2, hβ i hi]
  -- the support at the first age
  have hsup : D.x k * ζ k * -t ≤ exp (v k) := by have := (hf.1 k).2; rw [hcum k hk] at this; linarith
  have hhaz : ∀ i ∈ T, i ∈ D.failed → log (D.haz (zBase L y1 θ) β i) ≤ θ.2 + v i + |log (L.J (D.x i))| := fun i hi hfi => by
    have h1 : D.haz (zBase L y1 θ) β i ≤ (zBase L y1 θ).haz (D.x i) := by
      unfold AddData.haz; rw [hβ i hi]; linarith [mul_nonpos_of_nonpos_of_nonneg ht (hζ i hi).le]
    have h2 := log_le_log (hf.2 i hfi) h1
    rw [log_haz hL hD] at h2
    linarith [le_abs_self (log (L.J (D.x i)))]
  have hrow : ∀ i ∈ T, part D (zBase L y1 θ) β i ≤ D.n i * θ.2 + D.n i * (|c1| + |log (L.J (D.x i))|) + D.n i * max (v k) 0 - if i = l then D.n l / 4 * exp (v k) else 0 := by
    intro i hi
    have hn := (hD.n_pos i).le
    have hJ0 := abs_nonneg (log (L.J (D.x i)))
    have hp1 := mul_nonneg hn hσ'
    have hp2 := mul_nonneg hn (add_nonneg hc1' hJ0)
    have hp3 := mul_nonneg hn (le_max_right (v k) 0)
    rcases (hkmin i hi).eq_or_lt with hx | hx
    · -- seen at the first age
      have hil : i ≠ l := fun h => by rw [h] at hx; exact absurd hx hkl.ne
      have hvi : v i = v k := by simp only [hv, vAt, hx]
      rw [ite_eq_right hil, sub_zero]
      have h0 := mul_nonneg hn (hf.1 i).2
      by_cases hfi : i ∈ D.failed
      · rw [part_failed hfi]
        have h1 := hhaz i hi hfi
        rw [hvi] at h1
        have h2 := mul_le_mul_of_nonneg_left (show log (D.haz (zBase L y1 θ) β i) ≤ θ.2 + (|c1| + |log (L.J (D.x i))|) + max (v k) 0 by linarith [le_max_left (v k) 0]) hn
        linarith
      · have : part D (zBase L y1 θ) β i = -(D.n i * D.cum (zBase L y1 θ) β i) := by simp [part, hfi]
        rw [this]; linarith
    · -- seen later
      have hstep := hσ0 θ.2 ((le_max_left _ _).trans hσ) i hi hx
      have hvv : v i = v k + exp θ.2 * (L.y (D.x i) - L.y (D.x k)) := by simp only [hv, vAt]; ring
      have hr0 : 0 < r i := div_pos (mul_pos (hD.x_pos i) (hζ i hi)) (mul_pos hxk (hζ k hk))
      have hexp : exp (v k) * (2 * r i) ≤ exp (v i) := by
        rw [hvv, exp_add]
        exact mul_le_mul_of_nonneg_left (by linarith [add_one_le_exp (exp θ.2 * (L.y (D.x i) - L.y (D.x k)))]) (exp_pos _).le
      have hge : exp (v k) ≤ exp (v i) := exp_le_exp.2 (by rw [hvv]; have := mul_pos (exp_pos θ.2) (sub_pos.2 (L.y_lt hxk hx)); linarith)
      have hhalf : exp (v i) / 2 ≤ D.cum (zBase L y1 θ) β i := by
        rw [hcum i hi]
        have h1 : D.x i * (t * ζ i) = -(r i * (D.x k * ζ k * -t)) := by
          have := (hζ k hk).ne'; simp only [hr]; field_simp
        rw [h1]
        have := mul_le_mul_of_nonneg_left hsup hr0.le
        linarith
      have hlast : (if i = l then D.n l / 4 * exp (v k) else 0) ≤ D.n i / 4 * exp (v i) := by
        split_ifs with h
        · rw [h] at hge ⊢; exact mul_le_mul_of_nonneg_left hge (by positivity)
        · have := hD.n_pos i; positivity
      by_cases hfi : i ∈ D.failed
      · rw [part_failed hfi]
        have h1 := hhaz i hi hfi
        have h2 := hc1 (v i)
        have h3 := mul_le_mul_of_nonneg_left (show log (D.haz (zBase L y1 θ) β i) - D.cum (zBase L y1 θ) β i ≤ θ.2 + (|c1| + |log (L.J (D.x i))|) - 1 / 4 * exp (v i) by
          linarith [le_max_left (v i) 0, le_abs_self c1]) hn
        linarith
      · have : part D (zBase L y1 θ) β i = -(D.n i * D.cum (zBase L y1 θ) β i) := by simp [part, hfi]
        rw [this]
        have := mul_le_mul_of_nonneg_left hhalf hn
        have := mul_nonneg hn (exp_pos (v i)).le
        linarith
  have hsum := Finset.sum_le_sum hrow
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul, Finset.sum_ite_eq' T l, ite_eq_left hl] at hsum
  have h1 := hc2 (v k)
  have h2 : 0 ≤ (c3 + |c2|) * θ.2 := by positivity
  have h3 := le_abs_self c2
  linarith

/-- **Theorem A4** of additive_distributional.rst. Let every unit have at most one covariate that is not 0, and that one above 0. If two units of group 0 (all covariates 0) failed at different ages, and the units of every other group were not all seen at one age, a Weibull and a
Gumbel have a highest point. -/
theorem additive_best_in_groups (hL : IsExp L) (hD : D.Legal) (hi : D.Independent) (hgrp : ∀ i, D.z i = 0 ∨ ∃ j, 0 < D.z i j ∧ ∀ j', j' ≠ j → D.z i j' = 0)
    (h0 : ∃ a ∈ D.failed, ∃ b ∈ D.failed, D.z a = 0 ∧ D.z b = 0 ∧ D.x a < D.x b) (hj : ∀ j, (∃ i, 0 < D.z i j) → ∃ i k, 0 < D.z i j ∧ 0 < D.z k j ∧ D.x i ≠ D.x k) :
    ∃ m s β, IsAddBest D L m s β := by
  classical
  obtain ⟨a, haF, b, hbF, hza, hzb, hab⟩ := h0
  set y1 := L.y (D.x b) with hy1
  set δ := y1 - L.y (D.x a) with hδ
  have hδ0 : 0 < δ := sub_pos.2 (L.y_lt (hD.x_pos a) hab)
  have hna := hD.n_pos a
  have hnb := hD.n_pos b
  have hne : a ≠ b := fun h => by rw [h] at hab; exact lt_irrefl _ hab
  have hvb : ∀ θ, vAt D L y1 θ b = θ.1 := fun θ => by simp [vAt, hy1]
  have hva : ∀ θ, vAt D L y1 θ a = θ.1 - exp θ.2 * δ := fun θ => by simp only [vAt, hδ]; ring
  -- the two failures
  have hpair : ∀ i ∈ D.failed, D.z i = 0 → ∀ θ β, part D (zBase L y1 θ) β i = D.n i * (θ.2 + vAt D L y1 θ i + log (L.J (D.x i)) - exp (vAt D L y1 θ i)) := fun i hiF hz θ β => by
    rw [part_failed hiF]
    unfold AddData.haz AddData.cum
    rw [hz, dotProduct_zero, mul_zero, add_zero, add_zero, log_haz hL hD, (zBase_exp hL θ i).2]
  choose c hc0 hc using fun i => row_any (y1 := y1) hL hD i
  choose c' hc0' hc' using fun i => row_rises (y1 := y1) hL hD i
  -- one constant for each group
  have hgroup : ∀ j : Fin p, ∃ k σ0, 0 ≤ k ∧ 0 ≤ σ0 ∧ ∀ θ β, D.Finite (zBase L y1 θ) β → σ0 ≤ θ.2 → ∑ i with 0 < D.z i j, part D (zBase L y1 θ) β i ≤ k + k * θ.2 := by
    intro j
    have hdot : ∀ i, 0 < D.z i j → ∀ β : Fin p → ℝ, β ⬝ᵥ D.z i = β j * D.z i j := fun i hij β => by
      rcases hgrp i with h | ⟨j', h1, h2⟩
      · rw [h] at hij; exact absurd hij (lt_irrefl _)
      · have : j' = j := by by_contra hne; exact absurd (h2 j (Ne.symm hne)) hij.ne'
        subst this
        exact Finset.sum_eq_single j' (fun k _ hk => by rw [h2 k hk, mul_zero]) (fun h => absurd (Finset.mem_univ _) h)
    set T := Finset.univ.filter fun i => 0 < D.z i j with hT
    have hTm : ∀ i ∈ T, 0 < D.z i j := fun i hi => (Finset.mem_filter.1 hi).2
    set k1 := ∑ i ∈ T, (c' i + D.n i) with hk1
    have hk10 : 0 ≤ k1 := Finset.sum_nonneg fun i _ => add_nonneg (hc0' i) (hD.n_pos i).le
    have hrise : ∀ θ β, D.Finite (zBase L y1 θ) β → 0 ≤ θ.2 → 0 ≤ β j → ∑ i ∈ T, part D (zBase L y1 θ) β i ≤ k1 + k1 * θ.2 := fun θ β hf hσ hb => by
      rw [hk1, Finset.sum_mul, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun i hi => ?_
      have := hc' i θ β hf hσ (by rw [hdot i (hTm i hi)]; exact mul_nonneg hb (hTm i hi).le)
      have := mul_nonneg (hc0' i) hσ
      have := (hD.n_pos i).le
      nlinarith
    by_cases hTe : ∃ i, 0 < D.z i j
    · obtain ⟨i, k, h1, h2, h3⟩ := hj j hTe
      obtain ⟨k2, σ0, hk2, hσ0, hfall⟩ := group_falls (y1 := y1) hL hD (T := T) (ζ := fun i => D.z i j) hTm ⟨i, Finset.mem_filter.2 ⟨Finset.mem_univ i, h1⟩, k, Finset.mem_filter.2 ⟨Finset.mem_univ k, h2⟩, h3⟩
      refine ⟨k1 + k2, σ0, add_nonneg hk10 hk2, hσ0, fun θ β hf hσ => ?_⟩
      have hσ' := hσ0.trans hσ
      rcases le_total 0 (β j) with hb | hb
      · have := hrise θ β hf hσ' hb
        have := mul_nonneg hk2 hσ'; linarith
      · have := hfall θ β (β j) hf hσ hb fun i hi => hdot i (hTm i hi) β
        have := mul_nonneg hk10 hσ'; linarith
    · refine ⟨0, 0, le_rfl, le_rfl, fun θ β _ _ => ?_⟩
      have : T = ∅ := Finset.filter_eq_empty_iff.2 fun i _ h => hTe ⟨i, h⟩
      rw [this]; simp
  choose k σ0 hk0 hσ0 hk using hgroup
  -- the sum by groups
  have hsplit : ∀ f : ι → ℝ, ∑ i, f i = ∑ i with D.z i = 0, f i + ∑ j, ∑ i with 0 < D.z i j, f i := fun f => by
    have h1 : ∀ i, f i = (if D.z i = 0 then f i else 0) + ∑ j, if 0 < D.z i j then f i else 0 := fun i => by
      rcases hgrp i with h | ⟨j, h1, h2⟩
      · simp [h]
      · have hz : D.z i ≠ 0 := fun h => by rw [h] at h1; exact lt_irrefl _ h1
        rw [ite_eq_right hz, zero_add, Finset.sum_eq_single j (fun j' _ h => by rw [h2 j' h]; simp) (fun h => absurd (Finset.mem_univ _) h), ite_eq_left h1]
    calc ∑ i, f i = ∑ i, ((if D.z i = 0 then f i else 0) + ∑ j, if 0 < D.z i j then f i else 0) := Finset.sum_congr rfl fun i _ => h1 i
      _ = _ := by rw [Finset.sum_add_distrib, Finset.sum_comm, ← Finset.sum_filter]; congr 1; exact Finset.sum_congr rfl fun j _ => (Finset.sum_filter _ _).symm
  set S0 := Finset.univ.filter fun i => D.z i = 0 with hS0
  have haS : a ∈ S0 := Finset.mem_filter.2 ⟨Finset.mem_univ a, hza⟩
  have hbS : b ∈ S0.erase a := Finset.mem_erase.2 ⟨hne.symm, Finset.mem_filter.2 ⟨Finset.mem_univ b, hzb⟩⟩
  set M := D.n a + D.n b with hM
  have hM0 : 0 < M := by positivity
  set j0 := D.n a * |log (L.J (D.x a))| + D.n b * |log (L.J (D.x b))| with hj0
  have hj00 : 0 ≤ j0 := by positivity
  obtain ⟨c4, hc4⟩ := line_exp M hM0.le hnb
  -- large `s`
  set σm := ∑ j, σ0 j with hσm
  have hσm0 : 0 ≤ σm := Finset.sum_nonneg fun j _ => hσ0 j
  set C1 := ∑ i, (c' i + D.n i) + ∑ j, k j + M + j0 + |c4| with hC1
  have hsum1 : 0 ≤ ∑ i, (c' i + D.n i) := Finset.sum_nonneg fun i _ => add_nonneg (hc0' i) (hD.n_pos i).le
  have hsum2 : 0 ≤ ∑ j, k j := Finset.sum_nonneg fun j _ => hk0 j
  have hC10 : 0 ≤ C1 := by positivity
  let E1 : ℝ × ℝ → ℝ := fun θ => C1 + C1 * θ.2 - D.n a * δ * exp θ.2
  have hE1 : ∀ θ β, D.Finite (zBase L y1 θ) β → σm ≤ θ.2 → D.logLik (zBase L y1 θ) β ≤ E1 θ := by
    intro θ β hf hσ
    have hσ' := hσm0.trans hσ
    rw [logLik_parts, hsplit, ← Finset.add_sum_erase _ _ haS, ← Finset.add_sum_erase _ _ hbS, hpair a haF hza, hpair b hbF hzb, hva, hvb]
    have h1 : ∑ i ∈ (S0.erase a).erase b, part D (zBase L y1 θ) β i ≤ ∑ i, (c' i + D.n i) * (1 + θ.2) := by
      refine (Finset.sum_le_sum (g := fun i => (c' i + D.n i) * (1 + θ.2)) fun i hi => ?_).trans
        (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun i _ _ => mul_nonneg (add_nonneg (hc0' i) (hD.n_pos i).le) (by linarith))
      have hz : D.z i = 0 := (Finset.mem_filter.1 (Finset.mem_of_mem_erase (Finset.mem_of_mem_erase hi))).2
      have := hc' i θ β hf hσ' (by rw [hz, dotProduct_zero])
      have := mul_nonneg (hc0' i) hσ'
      have := (hD.n_pos i).le
      linarith
    have h2 : ∑ j, ∑ i with 0 < D.z i j, part D (zBase L y1 θ) β i ≤ ∑ j, k j * (1 + θ.2) := Finset.sum_le_sum fun j _ => by
      have := hk j θ β hf ((Finset.single_le_sum (fun j _ => hσ0 j) (Finset.mem_univ j)).trans hσ); linarith
    rw [← Finset.sum_mul] at h1 h2
    have h3 := hc4 θ.1
    have h4 := mul_le_mul_of_nonneg_left (le_max_left θ.1 0) hM0.le
    have h5 := mul_le_mul_of_nonneg_left (le_abs_self (log (L.J (D.x a)))) hna.le
    have h6 := mul_le_mul_of_nonneg_left (le_abs_self (log (L.J (D.x b)))) hnb.le
    have h7 := mul_pos hna (exp_pos (θ.1 - exp θ.2 * δ))
    have h8 := le_abs_self c4
    have h9 : 0 ≤ (j0 + |c4|) * θ.2 := by positivity
    simp only [E1, hC1, hM] at *
    linarith
  -- any `s`
  set C2 := ∑ i, c i + j0 with hC2
  let E2 : ℝ × ℝ → ℝ := fun θ => C2 + ∑ i, D.n i * max (θ.2 + vAt D L y1 θ i + log (L.J (D.x i))) 0 + M * (θ.2 + θ.1) - D.n b * exp θ.1
  have hE2 : ∀ θ β, D.Finite (zBase L y1 θ) β → D.logLik (zBase L y1 θ) β ≤ E2 θ := by
    intro θ β hf
    have haU : a ∈ (Finset.univ : Finset ι) := Finset.mem_univ a
    have hbU : b ∈ (Finset.univ : Finset ι).erase a := Finset.mem_erase.2 ⟨hne.symm, Finset.mem_univ b⟩
    rw [logLik_parts, ← Finset.add_sum_erase _ _ haU, ← Finset.add_sum_erase _ _ hbU, hpair a haF hza, hpair b hbF hzb, hva, hvb]
    have h1 : ∑ i ∈ (Finset.univ.erase a).erase b, part D (zBase L y1 θ) β i ≤ ∑ i, (c i + D.n i * max (θ.2 + vAt D L y1 θ i + log (L.J (D.x i))) 0) :=
      (Finset.sum_le_sum fun i _ => hc i θ β hf).trans
        (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun i _ _ => add_nonneg (hc0 i) (mul_nonneg (hD.n_pos i).le (le_max_right _ _)))
    rw [Finset.sum_add_distrib] at h1
    have h5 := mul_le_mul_of_nonneg_left (le_abs_self (log (L.J (D.x a)))) hna.le
    have h6 := mul_le_mul_of_nonneg_left (le_abs_self (log (L.J (D.x b)))) hnb.le
    have h7 := mul_pos hna (exp_pos (θ.1 - exp θ.2 * δ))
    have h8 : 0 < D.n a * (exp θ.2 * δ) := by positivity
    simp only [E2, hC2, hj0, hM]
    linarith
  let E : ℝ × ℝ → ℝ := fun θ => if σm ≤ θ.2 then min (E1 θ) (E2 θ) else E2 θ
  have hE : ∀ θ β, D.Finite (zBase L y1 θ) β → D.logLik (zBase L y1 θ) β ≤ E θ := fun θ β hf => by
    simp only [E]
    split_ifs with h
    · exact le_min (hE1 θ β hf h) (hE2 θ β hf)
    · exact hE2 θ β hf
  have hEE2 : ∀ θ, E θ ≤ E2 θ := fun θ => by
    simp only [E]; split_ifs
    exacts [min_le_right _ _, le_rfl]
  have hfall : ∀ (U : Ultrafilter ℕ) (u : ℕ → ℝ × ℝ) (x y : EReal), (U : Filter ℕ) ≤ atTop → Tendsto (fun n => ((u n).1 : EReal)) U (𝓝 x) → Tendsto (fun n => ((u n).2 : EReal)) U (𝓝 y) →
      (x = ⊤ ∨ x = ⊥ ∨ y = ⊤ ∨ y = ⊥) → Tendsto (fun n => E (u n)) U atBot := by
    intro U u x y _ hx hy hoff
    have expo : ∀ (A B : ℝ) {κ : ℝ}, 0 < κ → Tendsto (fun t : ℝ => A + B * t - κ * exp t) atTop atBot := fun A B κ hκ => by
      have h1 : Tendsto (fun t : ℝ => t * (B - κ * (exp t / t))) atTop atBot := by
        have h2 : Tendsto (fun t : ℝ => exp t / t) atTop atTop := by simpa using tendsto_exp_div_pow_atTop 1
        have h3 : Tendsto (fun t : ℝ => B - κ * (exp t / t)) atTop atBot :=
          (tendsto_atBot_add_const_left _ B (tendsto_neg_atTop_atBot.comp (h2.const_mul_atTop hκ))).congr fun t => by simp only [Function.comp]; ring
        exact tendsto_id.atTop_mul_atBot₀ h3
      refine (tendsto_atBot_add_const_left _ A h1).congr' ?_
      filter_upwards [eventually_gt_atTop 0] with t ht
      field_simp; ring
    by_cases hyt : y = ⊤
    · rw [hyt] at hy
      have hσ : Tendsto (fun n => (u n).2) U atTop := EReal.tendsto_coe_nhds_top_iff.1 hy
      refine tendsto_atBot_mono' _ ?_ ((expo C1 C1 (mul_pos hna hδ0)).comp hσ)
      filter_upwards [hσ.eventually_ge_atTop σm] with n hn
      simp only [E]; rw [ite_eq_left hn]; exact min_le_left _ _
    · obtain ⟨S, hS⟩ : ∃ S : ℝ, ∀ᶠ n in (U : Filter ℕ), (u n).2 ≤ S := by
        obtain ⟨S, hS, -⟩ := EReal.lt_iff_exists_real_btwn.1 (lt_top_iff_ne_top.2 hyt)
        exact ⟨S, (hy.eventually_lt_const hS).mono fun n hn => (EReal.coe_lt_coe_iff.1 hn).le⟩
      -- the sum over the failures, with `s` at most `e ^ S`
      set N := ∑ i, D.n i with hN
      have hN0 : 0 ≤ N := Finset.sum_nonneg fun i _ => (hD.n_pos i).le
      set A := ∑ i, D.n i * (|S| + exp S * |L.y (D.x i) - y1| + |log (L.J (D.x i))|) with hA
      have hbig : ∀ᶠ n in (U : Filter ℕ), ∑ i, D.n i * max ((u n).2 + vAt D L y1 (u n) i + log (L.J (D.x i))) 0 ≤ A + N * max (u n).1 0 := by
        filter_upwards [hS] with n hn
        rw [hA, hN, Finset.sum_mul, ← Finset.sum_add_distrib]
        refine Finset.sum_le_sum fun i _ => ?_
        rw [← mul_add]
        refine mul_le_mul_of_nonneg_left (max_le ?_ (by positivity)) (hD.n_pos i).le
        have h1 : exp (u n).2 * (L.y (D.x i) - y1) ≤ exp S * |L.y (D.x i) - y1| :=
          (mul_le_mul_of_nonneg_left (le_abs_self _) (exp_pos _).le).trans (mul_le_mul_of_nonneg_right (exp_le_exp.2 hn) (abs_nonneg _))
        unfold vAt
        linarith [le_abs_self S, le_max_left (u n).1 0, le_abs_self (log (L.J (D.x i)))]
      by_cases hxt : x = ⊤
      · rw [hxt] at hx
        have hv : Tendsto (fun n => (u n).1) U atTop := EReal.tendsto_coe_nhds_top_iff.1 hx
        refine tendsto_atBot_mono' _ ?_ ((expo (C2 + A + M * S) (N + M) hnb).comp hv)
        filter_upwards [hS, hbig, hv.eventually_ge_atTop 0] with n n1 n2 n3
        refine (hEE2 _).trans ?_
        rw [max_eq_left n3] at n2
        have := mul_le_mul_of_nonneg_left n1 hM0.le
        simp only [E2, Function.comp]; linarith
      · obtain ⟨Z, hZ⟩ : ∃ Z : ℝ, ∀ᶠ n in (U : Filter ℕ), (u n).1 ≤ Z := by
          obtain ⟨Z, hZ, -⟩ := EReal.lt_iff_exists_real_btwn.1 (lt_top_iff_ne_top.2 hxt)
          exact ⟨Z, (hx.eventually_lt_const hZ).mono fun n hn => (EReal.coe_lt_coe_iff.1 hn).le⟩
        have hdown : Tendsto (fun n => (u n).2 + (u n).1) U atBot := by
          by_cases hyb : y = ⊥
          · rw [hyb] at hy
            refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_right _ Z (EReal.tendsto_coe_nhds_bot_iff.1 hy))
            filter_upwards [hZ] with n n1 using add_le_add le_rfl n1
          · have hxb : x = ⊥ := by tauto
            rw [hxb] at hx
            refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_left _ S (EReal.tendsto_coe_nhds_bot_iff.1 hx))
            filter_upwards [hS] with n n1 using add_le_add n1 le_rfl
        refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_left _ (C2 + A + N * max Z 0) (hdown.const_mul_atBot hM0))
        filter_upwards [hbig, hZ] with n n1 n2
        refine (hEE2 _).trans ?_
        have h1 := mul_le_mul_of_nonneg_left (max_le_max_right 0 n2) hN0
        have h2 := mul_pos hnb (exp_pos (u n).1)
        simp only [E2]; linarith
  have hcurve : ∀ i, Continuous fun θ : ℝ × ℝ => θ.1 + exp θ.2 * (L.y (D.x i) - y1) := fun i => by fun_prop
  obtain ⟨θ, β, hfin, hmax⟩ := best_of_falls hD hi (F := zBase L y1)
    (fun i => by
      have : (fun θ => (zBase L y1 θ).haz (D.x i)) = fun θ => exp θ.2 * L.g (θ.1 + exp θ.2 * (L.y (D.x i) - y1)) * L.J (D.x i) := funext fun θ => (zBase_eq L y1 θ _).1
      rw [this]; exact ((continuous_exp.comp continuous_snd).mul (L.continuous_g.comp (hcurve i))).mul continuous_const)
    (fun i => by
      have : (fun θ => (zBase L y1 θ).cum (D.x i)) = fun θ => L.G (θ.1 + exp θ.2 * (L.y (D.x i) - y1)) := funext fun θ => (zBase_eq L y1 θ _).2
      rw [this]; exact L.continuous_G.comp (hcurve i))
    (fun θ i => L.base_haz_pos _ (exp_pos _) (hD.x_pos i)) (fun θ i => (L.base_cum_pos _ _ _).le) hE hfall
  refine ⟨_, _, β, exp_pos θ.2, hfin, fun m' s' β' hs' hf' => ?_⟩
  have e1 : L.base m' s' = zBase L y1 (s' * (y1 - m'), log s') := by
    simp only [zBase, exp_log hs']
    congr 1; field_simp; ring
  rw [e1] at hf' ⊢
  exact hmax _ β' hf'

end Surpyval.AdditiveGroups

#print axioms Surpyval.AdditiveGroups.additive_best_in_groups
