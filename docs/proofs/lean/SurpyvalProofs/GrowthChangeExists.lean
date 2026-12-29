import SurpyvalProofs.GrowthChangeBest

/-!
# A change at a time: Theorem 15

Theorem 15 of `docs/proofs/growth.rst`. `Gaps` is a finite list of stretches of time from `y j` to `z j` between failures, in which the change may be, with the failures `E j` before it; a time that is given is a stretch with `y j = z j`. The end `z j` is the limit just before a failure, if one is there.

`growth_change_cox_many`, `growth_change_goel_many` are the statement over many times, `growth_change_cox`, `growth_change_goel` that for a given time, in the parameters of the package, `growth_change_unbounded_early`, `growth_change_unbounded_late` that without the conditions there is no upper bound, and `growth_change_enough` the condition that is enough.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthChangeExists

open GrowthRates GrowthInflectionModel GrowthInflectionLimits GrowthChangeModel GrowthChangeShares GrowthChangeBest

variable {ι : Type*} [Fintype ι] {D : OneSystem ι}

/-- The stretches in which the change may be. -/
structure Gaps {J : Type*} (D : OneSystem ι) (E : J → Finset ι) (y z : J → ℝ) : Prop where
  le : ∀ j, y j ≤ z j
  first : ∀ j, Place D (E j) (y j)
  last : ∀ j, Place D (E j) (z j)

/-- The two ends of each. -/
def endOf {J : Type*} (y z : J → ℝ) (q : J × Bool) : ℝ := if q.2 then z q.1 else y q.1

lemma end_place {J : Type*} {E : J → Finset ι} {y z : J → ℝ} (g : Gaps D E y z) (q : J × Bool) : Place D (E q.1) (endOf y z q) := by
  obtain ⟨j, b⟩ := q
  cases b
  · exact g.first j
  · exact g.last j

/-- By Theorem 13 the ends are enough. -/
lemma ends_enough {J : Type*} (h : D.Legal) {E : J → Finset ι} {y z : J → ℝ} (g : Gaps D E y z) {b k M : ℝ} (hk : 0 < k) (le : ∀ q : J × Bool, changeP D (E q.1) b k (endOf y z q) ≤ M) (j : J) {τ : ℝ} (hτ : τ ∈ Icc (y j) (z j)) : changeP D (E j) b k τ ≤ M := by
  have c := ((growth_change_convex h (E j) b hk).subset (Icc_subset_Icc (g.first j).after.le (g.last j).till.le) (convex_Icc _ _)).le_max_of_mem_Icc (left_mem_Icc.2 (g.le j)) (right_mem_Icc.2 (g.le j)) hτ
  exact c.trans (max_le (le (j, false)) (le (j, true)))

/-- The highest over finitely many places, `v` in a closed set. -/
lemma many_highest {Q : Type*} [Finite Q] [Nonempty Q] (h : D.Legal) {F : Q → Finset ι} {τ : Q → ℝ} (pl : ∀ q, Place D (F q) (τ q)) {V : Set ℝ} (hV : IsClosed V) (h0 : (0:ℝ) ∈ V) (later : ∀ q, ∃ i, i ∉ F q ∧ τ q < D.x i) (hv : V ⊆ Ici 0 ∨ ∀ q, ∃ i ∈ F q, D.x i < τ q) :
    ∃ q, ∃ v ∈ V, ∃ p ∈ Ioo (0:ℝ) 1, ∀ q', ∀ v' ∈ V, ∀ p' ∈ Ioo (0:ℝ) 1, shareP D (F q') (τ q') v' p' ≤ shareP D (F q) (τ q) v p := by
  choose v hvV p hp top using fun q => share_highest h (pl q) hV h0 (later q) (hv.imp id fun e => e q)
  obtain ⟨q, hq⟩ := Finite.exists_max fun q => shareP D (F q) (τ q) (v q) (p q)
  exact ⟨q, v q, hvV q, p q, hp q, fun q' v' hv' p' hp' => (top q' v' hv' p' hp').trans (hq q')⟩

/-- **Theorem 15** of growth.rst, `CoxLewis` over many times: there is a best fit if some failure is before each time of the change itself, and some failure is later than each end just before a failure. -/
theorem growth_change_cox_many {J : Type*} [Finite J] [Nonempty J] (h : D.Legal) {E : J → Finset ι} {y z : J → ℝ} (g : Gaps D E y z) (bef : ∀ j, ∃ i ∈ E j, D.x i < y j) (later : ∀ j, ∃ i, i ∉ E j ∧ z j < D.x i) :
    ∃ j, ∃ τ ∈ Icc (y j) (z j), ∃ b k, 0 < k ∧ ∀ j', ∀ τ' ∈ Icc (y j') (z j'), ∀ b' k', 0 < k' → changeP D (E j') b' k' τ' ≤ changeP D (E j) b k τ := by
  have pl := end_place g
  obtain ⟨q, v, -, p, hp, top⟩ := many_highest (Q := J × Bool) (F := fun q => E q.1) (τ := endOf y z) h pl isClosed_univ (mem_univ 0)
    (fun q => by
      obtain ⟨i, hi, l⟩ := later q.1
      refine ⟨i, hi, lt_of_le_of_lt ?_ l⟩
      unfold endOf; split_ifs; exacts [le_rfl, g.le _])
    (Or.inr fun q => by
      obtain ⟨i, hi, l⟩ := bef q.1
      refine ⟨i, hi, lt_of_lt_of_le l ?_⟩
      unfold endOf; split_ifs; exacts [g.le _, le_rfl])
  obtain ⟨b, k, hk, -, -, -, e⟩ := change_back (D := D) (pl q).after (pl q).till (E q.1) v hp.1 hp.2
  refine ⟨q.1, endOf y z q, ?_, b, k, hk, fun j' τ' hτ' b' k' hk' => ends_enough h g hk' (fun q' => ?_) j' hτ'⟩
  · unfold endOf; split_ifs; exacts [right_mem_Icc.2 (g.le _), left_mem_Icc.2 (g.le _)]
  · obtain ⟨p0, p1, -, -, e'⟩ := change_coords (D := D) (pl q').after (pl q').till (E q'.1) (b := b') hk'
    rw [e, e']; exact top q' _ (mem_univ _) _ ⟨p0, p1⟩

/-- **Theorem 15** of growth.rst, `GoelOkumoto` over many times, some failure being later than each end just before a failure: there is a best fit if and only if some `P` with `b > 0` is at least as high as every one at `b = 0`, that of a constant rate that changes. -/
theorem growth_change_goel_many {J : Type*} [Finite J] [Nonempty J] (h : D.Legal) {E : J → Finset ι} {y z : J → ℝ} (g : Gaps D E y z) (later : ∀ j, ∃ i, i ∉ E j ∧ z j < D.x i) :
    (∃ j, ∃ τ ∈ Icc (y j) (z j), ∃ b k, 0 < b ∧ 0 < k ∧ ∀ j', ∀ τ' ∈ Icc (y j') (z j'), ∀ b' k', 0 < b' → 0 < k' → changeP D (E j') b' k' τ' ≤ changeP D (E j) b k τ) ↔
    ∃ j, ∃ τ ∈ Icc (y j) (z j), ∃ b k, 0 < b ∧ 0 < k ∧ ∀ j', ∀ τ' ∈ Icc (y j') (z j'), ∀ k', 0 < k' → changeP D (E j') 0 k' τ' ≤ changeP D (E j) b k τ := by
  have pl := end_place g
  have inn : ∀ q : J × Bool, endOf y z q ∈ Icc (y q.1) (z q.1) := fun q => by unfold endOf; split_ifs; exacts [right_mem_Icc.2 (g.le _), left_mem_Icc.2 (g.le _)]
  have lat : ∀ q : J × Bool, ∃ i, i ∉ E q.1 ∧ endOf y z q < D.x i := fun q => by
    obtain ⟨i, hi, l⟩ := later q.1
    exact ⟨i, hi, (inn q).2.trans_lt l⟩
  constructor
  · rintro ⟨j, τ, hτ, b, k, hb, hk, top⟩
    refine ⟨j, τ, hτ, b, k, hb, hk, fun j' τ' hτ' k' hk' => ?_⟩
    -- `P` at `b = 0` is a limit of `P`
    have pl' : D.s < τ' ∧ τ' < D.T := ⟨(g.first j').after.trans_le hτ'.1, hτ'.2.trans_lt (g.last j').till⟩
    have L := len_pos (D := D) hk' pl'.1.le pl'.2.le h.long
    have c : ContinuousAt (fun b => changeP D (E j') b k' τ') 0 := by
      classical
      have e : ContinuousAt (fun b : ℝ => log (ee (-b) (len D k' τ'))) 0 := (ee_tend (F := 𝓝 0) (b := fun b : ℝ => -b) (v := fun _ => len D k' τ') (continuous_neg.tendsto 0) tendsto_const_nhds).log (ee_pos _ L).ne'
      have a1 : Continuous fun b : ℝ => b * A1 D (E j') τ' := by fun_prop
      have a2 : Continuous fun b : ℝ => b * k' * A2 D (E j') τ' := by fun_prop
      unfold changeP
      exact ((continuousAt_const.sub a1.continuousAt).sub a2.continuousAt).sub (e.const_mul D.N)
    refine le_of_tendsto (c.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))) ?_
    filter_upwards [self_mem_nhdsWithin] with b' hb' using top j' τ' hτ' b' k' hb' hk'
  · rintro ⟨j, τ, hτ, b, k, hb, hk, top⟩
    obtain ⟨q, v, hv, p, hp, best⟩ := many_highest (Q := J × Bool) (F := fun q => E q.1) (τ := endOf y z) h pl isClosed_Ici (self_mem_Ici (a := (0:ℝ))) lat (Or.inl le_rfl)
    obtain ⟨b1, k1, hk1, pos, zero, -, e⟩ := change_back (D := D) (pl q).after (pl q).till (E q.1) v hp.1 hp.2
    have all : ∀ j', ∀ τ' ∈ Icc (y j') (z j'), ∀ b' k', 0 < b' → 0 < k' → changeP D (E j') b' k' τ' ≤ changeP D (E q.1) b1 k1 (endOf y z q) := fun j' τ' hτ' b' k' hb' hk' =>
      ends_enough h g hk' (fun q' => by
        obtain ⟨p0, p1, -, -, e'⟩ := change_coords (D := D) (pl q').after (pl q').till (E q'.1) (b := b') hk'
        rw [e, e']; exact best q' _ (mul_nonneg hb'.le (len_pos (D := D) hk' (pl q').after.le (pl q').till.le h.long).le) _ ⟨p0, p1⟩) j' hτ'
    rcases (show 0 ≤ v from hv).eq_or_lt with z0 | z0
    · -- the highest is at the limit, and the curve in hand is no lower
      refine ⟨j, τ, hτ, b, k, hb, hk, fun j' τ' hτ' b' k' hb' hk' => (all j' τ' hτ' b' k' hb' hk').trans ?_⟩
      rw [zero z0.symm]; exact top q.1 _ (inn q) k1 hk1
    · exact ⟨q.1, _, inn q, b1, k1, pos z0, hk1, all⟩

/-! ## Without the conditions -/

section
variable {E : Finset ι} {τ : ℝ} (h : D.Legal) (pl : Place D E τ)
include h pl

/-- **Theorem 15** of growth.rst: if no failure is before `τ` itself, a `CoxLewis` with a rate that rises has no upper bound of its likelihood. -/
theorem growth_change_unbounded_early (none : ∀ i ∈ E, D.x i = τ) (M : ℝ) : ∃ b k, b < 0 ∧ 0 < k ∧ M < changeP D E b k τ := by
  obtain ⟨n1, n2⟩ := counts_pos h pl
  have e1 : aa1 D E τ = D.N := by
    have := a1_from_end h pl
    rw [Finset.sum_eq_zero fun i hi => by rw [none i hi, sub_self, mul_zero], zero_div] at this; linarith
  set n₁ := D.many E
  set n₂ := D.N - n₁
  have N := N_pos h
  have low : ∀ u : ℝ, 2 ≤ u → n₁ * log u + (n₁ * log (1 / 2) - (D.N - aa2 D E τ) + fixedC D E τ) ≤ shareP D E τ (-u) (1 - 1 / u) := fun u hu => by
    have u0 : 0 < u := by linarith
    have i : 1 / u ≤ 1 / 2 := one_div_le_one_div_of_le (by norm_num) hu
    have a : n₁ * log (1 / 2) ≤ n₁ * log (1 - 1 / u) := mul_le_mul_of_nonneg_left (log_le_log (by norm_num) (by linarith)) n1.le
    have w : log u - u ≤ ww (-u) := by
      rw [ww_neg, ww_eq u0.ne']
      have x := exp_pos (-u)
      have y : exp (-u) < 1 := Real.exp_lt_one_iff.2 (by linarith)
      rw [log_div (by linarith) u0.ne']
      have := log_nonpos (by linarith : 0 ≤ 1 - exp (-u)) (by linarith); linarith
    have w' := mul_le_mul_of_nonneg_left w N.le
    have l : log (1 / u) = -log u := by rw [one_div, log_inv]
    unfold shareP bracket
    rw [sub_sub_cancel, l, e1]
    have v : u * (1 / u) = 1 := by field_simp
    have r : -(-u * ((1 - 1 / u) * D.N + 1 / u * aa2 D E τ)) = u * D.N - u * (1 / u) * D.N + u * (1 / u) * aa2 D E τ := by ring
    rw [v] at r
    have s : D.N * log u = n₁ * log u + n₂ * log u := by simp only [n₂]; ring
    linarith
  have t : Tendsto (fun u : ℝ => n₁ * log u + (n₁ * log (1 / 2) - (D.N - aa2 D E τ) + fixedC D E τ)) atTop atTop := tendsto_atTop_add_const_right _ _ (tendsto_log_atTop.const_mul_atTop n1)
  obtain ⟨u, hu, hM⟩ := ((eventually_ge_atTop (2:ℝ)).and (t.eventually_gt_atTop M)).exists
  have u0 : 0 < u := by linarith
  have i : 1 / u ≤ 1 / 2 := one_div_le_one_div_of_le (by norm_num) hu
  have ip := one_div_pos.2 u0
  have p0 : 0 < 1 - 1 / u := by linarith
  have q0 : 0 < 1 - (1 - 1 / u) := by linarith
  obtain ⟨b, k, hk, -, -, neg, e⟩ := change_back (D := D) pl.after pl.till E (-u) p0 (by linarith)
  exact ⟨b, k, neg (by linarith), hk, by rw [e]; exact hM.trans_le (low u hu)⟩

/-- **Theorem 15** of growth.rst: with the change just before the last failures, all at `τ`, the likelihood has no upper bound, of a `GoelOkumoto` either: it rises as `n₂ log v`. -/
theorem growth_change_unbounded_late (none : ∀ i, i ∉ E → D.x i = τ) (M : ℝ) : ∃ b k, 0 < b ∧ 0 < k ∧ M < changeP D E b k τ := by
  classical
  obtain ⟨n1, n2⟩ := counts_pos h pl
  have e2 : aa2 D E τ = 0 := by
    unfold aa2 A2; rw [Finset.sum_eq_zero fun i hi => by rw [none i (Finset.mem_compl.1 hi), sub_self, mul_zero], zero_div]
  set n₁ := D.many E
  set n₂ := D.N - n₁ with en
  have N := N_pos h
  have low : ∀ u : ℝ, 2 ≤ u → n₂ * log u + (n₂ * log (1 / 2) - aa1 D E τ + fixedC D E τ) ≤ shareP D E τ u (1 / u) := fun u hu => by
    have u0 : 0 < u := by linarith
    have i : 1 / u ≤ 1 / 2 := one_div_le_one_div_of_le (by norm_num) hu
    have a : n₂ * log (1 / 2) ≤ n₂ * log (1 - 1 / u) := mul_le_mul_of_nonneg_left (log_le_log (by norm_num) (by linarith)) n2.le
    have w : log u ≤ ww u := by
      rw [ww_eq u0.ne']
      have x := exp_pos (-u)
      have y : exp (-u) < 1 := Real.exp_lt_one_iff.2 (by linarith)
      rw [log_div (by linarith) u0.ne']
      have := log_nonpos (by linarith : 0 ≤ 1 - exp (-u)) (by linarith); linarith
    have w' := mul_le_mul_of_nonneg_left w N.le
    have l : log (1 / u) = -log u := by rw [one_div, log_inv]
    unfold shareP bracket
    rw [l, e2]
    have v : u * (1 / u) = 1 := by field_simp
    have r : u * (1 / u * aa1 D E τ + (1 - 1 / u) * 0) = u * (1 / u) * aa1 D E τ := by ring
    rw [v, one_mul] at r
    have s : D.N * log u = n₁ * log u + n₂ * log u := by rw [en]; ring
    rw [r]; linarith
  have t : Tendsto (fun u : ℝ => n₂ * log u + (n₂ * log (1 / 2) - aa1 D E τ + fixedC D E τ)) atTop atTop := tendsto_atTop_add_const_right _ _ (tendsto_log_atTop.const_mul_atTop n2)
  obtain ⟨u, hu, hM⟩ := ((eventually_ge_atTop (2:ℝ)).and (t.eventually_gt_atTop M)).exists
  have u0 : 0 < u := by linarith
  have i : 1 / u ≤ 1 / 2 := one_div_le_one_div_of_le (by norm_num) hu
  obtain ⟨b, k, hk, pos, -, -, e⟩ := change_back (D := D) pl.after pl.till E u (one_div_pos.2 u0) (by linarith)
  exact ⟨b, k, pos u0, hk, by rw [e]; exact hM.trans_le (low u hu)⟩

/-! ## A condition that is enough -/

/-- How far on average the failures are through their part of the time watched, from 0 to 1. -/
noncomputable def through1 (D : OneSystem ι) (E : Finset ι) (τ : ℝ) : ℝ := (∑ i ∈ E, D.m i * (D.x i - D.s)) / (D.many E * (τ - D.s))
open Classical in
noncomputable def through2 (D : OneSystem ι) (E : Finset ι) (τ : ℝ) : ℝ := (∑ i ∈ Eᶜ, D.m i * (D.x i - τ)) / ((D.N - D.many E) * (D.T - τ))

/-- The page's `a_1 = n_1 u_1 + n_2` and `a_2 = n_2 u_2`. -/
lemma a_through : aa1 D E τ = D.many E * through1 D E τ + (D.N - D.many E) ∧ aa2 D E τ = (D.N - D.many E) * through2 D E τ := by
  classical
  obtain ⟨n1, n2⟩ := counts_pos h pl
  have u1 := sub_pos.2 pl.after
  have u2 := sub_pos.2 pl.till
  have e := many_add (D := D) E
  have e' : D.many Eᶜ = D.N - D.many E := by linarith
  constructor
  · unfold aa1 A1 through1; rw [e']; field_simp
  · unfold aa2 A2 through2; field_simp

omit h pl in
/-- `w(v) ≥ v / 2 - v ^ 2 / 6`. -/
lemma ww_near {v : ℝ} (hv : 0 < v) : v / 2 - v ^ 2 / 6 ≤ ww v := by
  have ex : ∀ x : ℝ, 0 ≤ x → exp (-x) ≤ 1 - x + x ^ 2 / 2 := fun x hx => by
    have d : ∀ t : ℝ, HasDerivAt (fun t => 1 - t + t ^ 2 / 2 - exp (-t)) (-1 + t + exp (-t)) t := fun t => by
      have a : HasDerivAt (fun t : ℝ => exp (-t)) (-exp (-t)) t := by simpa using (hasDerivAt_neg t).exp
      refine (((((hasDerivAt_id t).const_sub 1).add (((hasDerivAt_id t).pow 2).div_const 2))).sub a).congr_deriv ?_
      simp only [id]; push_cast; ring
    have up : MonotoneOn (fun t => 1 - t + t ^ 2 / 2 - exp (-t)) (Ici 0) := monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun t _ => (d t).continuousAt.continuousWithinAt) (fun t _ => (d t).differentiableAt.differentiableWithinAt) fun t _ => by
      rw [(d t).deriv]; linarith [add_one_le_exp (-t)]
    have := up (self_mem_Ici (a := (0:ℝ))) (show x ∈ Ici 0 from hx) hx
    simp at this; linarith
  have c1 : Continuous fun y => exp (-v * y) := by fun_prop
  have c2 : Continuous fun y => 1 - v * y + (v * y) ^ 2 / 2 := by fun_prop
  have i : ee (-v) 1 ≤ 1 - v / 2 + v ^ 2 / 6 := by
    have a := intervalIntegral.integral_mono_on (μ := volume) zero_le_one (c1.intervalIntegrable 0 1) (c2.intervalIntegrable 0 1) fun y hy => by have := ex (v * y) (mul_nonneg hv.le hy.1); rwa [← neg_mul] at this
    refine a.trans (le_of_eq ?_)
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun y => y - v * y ^ 2 / 2 + v ^ 2 * y ^ 3 / 6) (fun y _ => ?_) (c2.intervalIntegrable _ _)]
    · ring
    · refine (((hasDerivAt_id y).sub ((((hasDerivAt_id y).pow 2).const_mul v).div_const 2)).add ((((hasDerivAt_id y).pow 3).const_mul (v ^ 2)).div_const 6)).congr_deriv ?_
      simp only [id]; push_cast; ring
  have p := ee_pos (-v) one_pos
  have l := log_le_sub_one_of_pos p
  unfold ww; linarith

/-- **Theorem 15** of growth.rst, enough: at the best constant rate that changes at `τ`, if `n₁² u₁ + n₂² u₂ < (n₁² + n₂²) / 2`, some `GoelOkumoto` with a change at `τ` has a higher `P`. -/
theorem growth_change_enough {k₀ : ℝ} (hk₀ : 0 < k₀) (best : ∀ k, 0 < k → changeP D E 0 k τ ≤ changeP D E 0 k₀ τ)
    (cond : D.many E ^ 2 * through1 D E τ + (D.N - D.many E) ^ 2 * through2 D E τ < (D.many E ^ 2 + (D.N - D.many E) ^ 2) / 2) : ∃ b k, 0 < b ∧ 0 < k ∧ changeP D E 0 k₀ τ < changeP D E b k τ := by
  obtain ⟨n1, n2⟩ := counts_pos h pl
  obtain ⟨ea1, ea2⟩ := a_through h pl
  obtain ⟨p0, p1, -, -, e0⟩ := change_coords (D := D) pl.after pl.till E (b := 0) hk₀
  simp only [zero_mul] at e0
  set p := (τ - D.s) / len D k₀ τ
  have N := N_pos h
  -- the best share is `n₁ / n`
  have top : IsLocalMax (bracket (D.many E) (D.N - D.many E) (aa1 D E τ) (aa2 D E τ) 0) p := by
    filter_upwards [Ioo_mem_nhds p0 p1] with q hq
    obtain ⟨b, k, hk, -, z, -, e⟩ := change_back (D := D) pl.after pl.till E 0 hq.1 hq.2
    have := best k hk
    rw [z rfl] at e
    rw [e, e0] at this
    unfold shareP at this; linarith
  have q0 : 0 < 1 - p := by linarith
  have d : HasDerivAt (bracket (D.many E) (D.N - D.many E) (aa1 D E τ) (aa2 D E τ) 0) (D.many E * p⁻¹ + (D.N - D.many E) * (-1 / (1 - p))) p := by
    have l1 := (hasDerivAt_log p0.ne').const_mul (D.many E)
    have l2 := (((hasDerivAt_id p).const_sub 1).log q0.ne').const_mul (D.N - D.many E)
    have e : bracket (D.many E) (D.N - D.many E) (aa1 D E τ) (aa2 D E τ) 0 = fun p => D.many E * log p + (D.N - D.many E) * log (1 - p) := by funext p; unfold bracket; ring
    rw [e]; exact l1.add l2
  have z := top.hasDerivAt_eq_zero d
  have ep : p * D.N = D.many E := by field_simp at z; linarith
  -- the slope in `v`
  set g := D.N / 2 - (p * aa1 D E τ + (1 - p) * aa2 D E τ) with eg
  have g0 : 0 < g := by
    have e : D.N * g = D.N ^ 2 / 2 - (D.many E * (D.many E * through1 D E τ + (D.N - D.many E)) + (D.N - D.many E) * ((D.N - D.many E) * through2 D E τ)) := by
      rw [eg, ea1, ea2, ← ep]; ring
    have : 0 < D.N * g := by rw [e]; nlinarith
    exact pos_of_mul_pos_right this N.le
  set v := 3 * g / D.N with ev
  have v0 : 0 < v := by positivity
  obtain ⟨b, k, hk, pos, -, -, e⟩ := change_back (D := D) pl.after pl.till E v p0 p1
  refine ⟨b, k, pos v0, hk, ?_⟩
  rw [e, e0]
  have w := mul_le_mul_of_nonneg_left (ww_near v0) N.le
  have s : D.N * (v / 2 - v ^ 2 / 6) = v * (D.N / 2) - v * (g / 2) := by rw [ev]; field_simp; ring
  have r := mul_pos v0 g0
  unfold shareP bracket; rw [ww_zero]
  have t : v * (p * aa1 D E τ + (1 - p) * aa2 D E τ) = v * (D.N / 2) - v * g := by rw [eg]; ring
  rw [t]; linarith
end

/-- `w(v) ≤ v / 2`, as `w` is concave and `w(-v) = w(v) - v`. -/
lemma ww_half (v : ℝ) : ww v ≤ v / 2 := by
  have c := growth_change_w_concave.2 (mem_univ v) (mem_univ (-v)) (by norm_num : (0:ℝ) ≤ 1/2) (by norm_num : (0:ℝ) ≤ 1/2) (by norm_num)
  simp only [smul_eq_mul] at c
  rw [show 1/2 * v + 1/2 * -v = 0 by ring, ww_zero, ww_neg] at c; linarith

/-- How the code sees near `v = 0` that the limit is higher (Theorem 8 for a change): where the slope of `h` at `far`, `-(p a₁ + (1 - p) a₂)` at the best `p` there, and `n / 2` have a sum of 0 at most, every `P` with `0 < v ≤ far` is no higher than that at `v = 0`, and lower if the sum is below 0. -/
theorem growth_change_none {n₁ n₂ a₁ a₂ far p : ℝ} (h1 : 0 < n₁) (h2 : 0 < n₂) (hp : p ∈ Ioo (0:ℝ) 1) (top : ∀ q ∈ Ioo (0:ℝ) 1, bracket n₁ n₂ a₁ a₂ far q ≤ bracket n₁ n₂ a₁ a₂ far p) (slope : (n₁ + n₂) / 2 - (p * a₁ + (1 - p) * a₂) < 0) {v : ℝ} (hv : 0 < v) (hf : v ≤ far) :
    hh n₁ n₂ a₁ a₂ v + (n₁ + n₂) * ww v < hh n₁ n₂ a₁ a₂ 0 + (n₁ + n₂) * ww 0 := by
  obtain ⟨q, hq, e, topq, -⟩ := growth_change_top (a₁ := a₁) (a₂ := a₂) h1 h2 v
  have z := bracket_le (a₁ := a₁) (a₂ := a₂) h1 h2 0 hq
  have m : p * a₁ + (1 - p) * a₂ ≤ q * a₁ + (1 - q) * a₂ := by
    rcases hf.eq_or_lt with f | f
    · subst f
      have : p = q := (bracket_concave (a₁ := a₁) (a₂ := a₂) h1 h2 v).eq_of_isMaxOn (isMaxOn_iff.2 top) (isMaxOn_iff.2 topq) hp hq
      rw [this]
    · have a := topq p hp
      have b := top q hq
      unfold bracket at a b
      by_contra n
      have := mul_pos (sub_pos.2 f) (sub_pos.2 (not_le.1 n))
      linarith
  have w := mul_le_mul_of_nonneg_left (ww_half v) (add_pos h1 h2).le
  have d : bracket n₁ n₂ a₁ a₂ v q = bracket n₁ n₂ a₁ a₂ 0 q - v * (q * a₁ + (1 - q) * a₂) := by unfold bracket; ring
  have t := mul_le_mul_of_nonneg_left m hv.le
  have r := mul_neg_of_pos_of_neg hv slope
  rw [e, d, ww_zero]; linarith

/-! ## In the parameters of the package, at a given time -/

/-- No change at `τ` is more likely; `B` are the values of `b`. -/
def IsChangeBest (D : OneSystem ι) (B : Set ℝ) (τ A b k : ℝ) : Prop := 0 < A ∧ b ∈ B ∧ 0 < k ∧ ∀ A' b' k', 0 < A' → b' ∈ B → 0 < k' → growthLik D.hist (paced b' k' τ) A' ≤ growthLik D.hist (paced b k τ) A

lemma change_best_iff (h : D.Legal) {B : Set ℝ} {τ A b k : ℝ} (h1 : D.s ≤ τ) (h2 : τ ≤ D.T) : IsChangeBest D B τ A b k ↔ b ∈ B ∧ 0 < k ∧ A = D.hist.N / D.hist.G (paced b k τ) ∧ ∀ b' k', b' ∈ B → 0 < k' → changeP D (upTo D τ) b' k' τ ≤ changeP D (upTo D τ) b k τ := by
  have H := hist_legal h
  have fin : ∀ b k, 0 < k → D.hist.Finite (paced b k τ) := fun b k hk => (change_profile h hk h1 h2).1.1
  have val : ∀ b k, 0 < k → growthLik D.hist (paced b k τ) (D.hist.N / D.hist.G (paced b k τ)) = changeP D (upTo D τ) b k τ + D.hist.N * log D.hist.N - D.hist.N := fun b k hk => by
    rw [(growth_best_scale H (fin b k hk)).1, (change_profile h hk h1 h2).1.2]
  have sp : ∀ b k, 0 < k → 0 < D.hist.N / D.hist.G (paced b k τ) := fun b k hk => div_pos H.N_pos (fin b k hk).over_all
  constructor
  · rintro ⟨hA, hb, hk, top⟩
    have ea : A = D.hist.N / D.hist.G (paced b k τ) := by
      by_contra hne
      exact absurd (top _ _ _ (sp b k hk) hb hk) (not_le.2 ((growth_best_scale H (fin b k hk)).2 A hA hne))
    refine ⟨hb, hk, ea, fun b' k' hb' hk' => ?_⟩
    have := top _ _ _ (sp b' k' hk') hb' hk'
    rw [ea, val b k hk, val b' k' hk'] at this; linarith
  · rintro ⟨hb, hk, rfl, top⟩
    refine ⟨sp b k hk, hb, hk, fun A' b' k' hA' hb' hk' => ?_⟩
    have x : growthLik D.hist (paced b' k' τ) A' ≤ growthLik D.hist (paced b' k' τ) (D.hist.N / D.hist.G (paced b' k' τ)) := by
      rcases eq_or_ne A' (D.hist.N / D.hist.G (paced b' k' τ)) with e | e
      · rw [e]
      · exact ((growth_best_scale H (fin b' k' hk')).2 A' hA' e).le
    refine x.trans ?_
    rw [val b k hk, val b' k' hk']; linarith [top b' k' hb' hk']

section
variable {τ : ℝ} (h : D.Legal) (h1 : D.s < τ) (h2 : τ < D.T) (first : ∃ i, D.x i ≤ τ) (after : ∃ i, τ < D.x i)
include h1 h2 first after

lemma given_place : Place D (upTo D τ) τ ∧ ∃ i, i ∉ upTo D τ ∧ τ < D.x i := by
  obtain ⟨i, hi⟩ := first
  obtain ⟨j, hj⟩ := after
  have n : ∀ i, i ∉ upTo D τ ↔ τ < D.x i := fun i => by unfold upTo; simp
  exact ⟨⟨h1, h2, fun i hi => (Finset.mem_filter.1 hi).2, fun i hi => ((n i).1 hi).le, ⟨i, Finset.mem_filter.2 ⟨Finset.mem_univ i, hi⟩⟩, ⟨j, (n j).2 hj⟩⟩, j, (n j).2 hj, hj⟩

include h
/-- **Theorem 15** of growth.rst, `CoxLewis` at a given `τ`, with a failure up to it and one after it: there is a best fit if and only if some failure is before `τ` itself; if none is, the likelihood has no upper bound. -/
theorem growth_change_cox : ((∃ A b k, IsChangeBest D univ τ A b k) ↔ ∃ i, D.x i < τ) ∧ ((∀ i, ¬D.x i < τ) → ∀ M, ∃ b k, 0 < k ∧ M < changeP D (upTo D τ) b k τ) := by
  obtain ⟨pl, late⟩ := given_place h1 h2 first after
  have no : (∀ i, ¬D.x i < τ) → ∀ M, ∃ b k, 0 < k ∧ M < changeP D (upTo D τ) b k τ := fun n M => by
    obtain ⟨b, k, -, hk, e⟩ := growth_change_unbounded_early h pl (fun i hi => le_antisymm (Finset.mem_filter.1 hi).2 (not_lt.1 (n i))) M
    exact ⟨b, k, hk, e⟩
  refine ⟨⟨?_, ?_⟩, no⟩
  · rintro ⟨A, b, k, hb⟩
    by_contra n
    push Not at n
    obtain ⟨-, hk, -, top⟩ := (change_best_iff h h1.le h2.le).1 hb
    obtain ⟨b', k', hk', e⟩ := no (fun i => not_lt.2 (n i)) (changeP D (upTo D τ) b k τ)
    exact absurd (top b' k' (mem_univ _) hk') (not_le.2 e)
  · rintro ⟨i, hi⟩
    obtain ⟨-, t, ht, b, k, hk, top⟩ := growth_change_cox_many (J := Unit) h (E := fun _ => upTo D τ) (y := fun _ => τ) (z := fun _ => τ) ⟨fun _ => le_rfl, fun _ => pl, fun _ => pl⟩ (fun _ => ⟨i, Finset.mem_filter.2 ⟨Finset.mem_univ i, hi.le⟩, hi⟩) fun _ => late
    have et : t = τ := le_antisymm ht.2 ht.1
    subst et
    exact ⟨_, b, k, (change_best_iff h h1.le h2.le).2 ⟨mem_univ _, hk, rfl, fun b' k' _ hk' => top () _ ⟨le_rfl, le_rfl⟩ b' k' hk'⟩⟩

/-- **Theorem 15** of growth.rst, `GoelOkumoto` at a given `τ`, with a failure up to it and one after it: there is a best fit if and only if some fit has a `P` at least as high as every constant rate that changes at `τ`. -/
theorem growth_change_goel : (∃ A b k, IsChangeBest D (Ioi 0) τ A b k) ↔ ∃ b k, 0 < b ∧ 0 < k ∧ ∀ k', 0 < k' → changeP D (upTo D τ) 0 k' τ ≤ changeP D (upTo D τ) b k τ := by
  obtain ⟨pl, late⟩ := given_place h1 h2 first after
  have m := growth_change_goel_many (J := Unit) h (E := fun _ => upTo D τ) (y := fun _ => τ) (z := fun _ => τ) ⟨fun _ => le_rfl, fun _ => pl, fun _ => pl⟩ fun _ => late
  constructor
  · rintro ⟨A, b, k, hb⟩
    obtain ⟨b0, hk, -, top⟩ := (change_best_iff h h1.le h2.le).1 hb
    obtain ⟨-, t, ht, b', k', hb', hk', top'⟩ := m.1 ⟨(), τ, ⟨le_rfl, le_rfl⟩, b, k, b0, hk, fun _ t ht b' k' hb' hk' => by
      have et : t = τ := le_antisymm ht.2 ht.1
      rw [et]; exact top b' k' hb' hk'⟩
    have et : t = τ := le_antisymm ht.2 ht.1
    subst et
    exact ⟨b', k', hb', hk', fun k'' hk'' => top' () _ ⟨le_rfl, le_rfl⟩ k'' hk''⟩
  · rintro ⟨b, k, hb, hk, top⟩
    obtain ⟨-, t, ht, b', k', hb', hk', top'⟩ := m.2 ⟨(), τ, ⟨le_rfl, le_rfl⟩, b, k, hb, hk, fun _ t ht k' hk' => by
      have et : t = τ := le_antisymm ht.2 ht.1
      rw [et]; exact top k' hk'⟩
    have et : t = τ := le_antisymm ht.2 ht.1
    subst et
    exact ⟨_, b', k', (change_best_iff h h1.le h2.le).2 ⟨hb', hk', rfl, fun b'' k'' hb'' hk'' => top' () _ ⟨le_rfl, le_rfl⟩ b'' k'' hb'' hk''⟩⟩
end

end Surpyval.GrowthChangeExists

#print axioms Surpyval.GrowthChangeExists.growth_change_cox_many
#print axioms Surpyval.GrowthChangeExists.growth_change_goel_many
#print axioms Surpyval.GrowthChangeExists.growth_change_unbounded_early
#print axioms Surpyval.GrowthChangeExists.growth_change_unbounded_late
#print axioms Surpyval.GrowthChangeExists.growth_change_enough
#print axioms Surpyval.GrowthChangeExists.growth_change_cox
#print axioms Surpyval.GrowthChangeExists.growth_change_goel
#print axioms Surpyval.GrowthChangeExists.growth_change_none
