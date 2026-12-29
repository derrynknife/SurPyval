import SurpyvalProofs.TwoBest
import SurpyvalProofs.PhOneCurveRows
import SurpyvalProofs.RegressionsNumbers

/-!
# Two best answers at one shape

Theorem 5 of `docs/proofs/ph_one_curve.rst` (`two_highest_held`) and Theorem 6a (c) (`two_highest_more_groups`). The shape is held at 1. The three failures are `threeFailures` of `TwoBest.lean`, which has Theorem 5a, with the shape free.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.PhOneCurveTwo

/-- At the shape 1: `u - e^u + φ(u + g) + φ(u - g)`. -/
lemma three_one (u g : ℝ) : three 1 u g = u - exp u + cutPart (exp (-4)) (u + g) + cutPart (exp (-4)) (u - g) := by
  simp only [three, log_one, mul_one]; ring

/-- `ℓ > 2` at `u = 0`, `γ = 4`. -/
lemma three_one_point : 2 < three 1 0 4 := by
  rw [three_one, exp_zero]
  simp only [zero_add, zero_sub]
  have a : cutPart (exp (-4)) 4 > 3 := by
    have e : exp (-4) * exp 4 = 1 := by rw [← exp_add]; simp
    have p := chance_pos (exp_pos 4)
    have l : log (1 - exp (-exp 4)) < 0 := log_neg p (by linarith [exp_pos (-exp 4)])
    rw [cutPart, e]; linarith
  have b : cutPart (exp (-4)) (-4) > 0 := by
    set w := exp (-4) with hw
    have w0 : 0 < w := exp_pos _
    have w1 : w < 1 / 4 := by
      rw [hw, exp_neg, inv_lt_comm₀ (exp_pos _) (by norm_num)]
      linarith [add_one_lt_exp (show (4 : ℝ) ≠ 0 by norm_num)]
    have p := chance_pos w0
    -- `1 - e^(-w) < w e^(-w²)`
    have h1 : 1 - exp (-w) < w * (1 - w * w) := by
      have := RegressionsNumbers.cubic_le_exp (-w)
      nlinarith [mul_pos w0 w0, mul_pos (mul_pos w0 w0) w0]
    have h2 : 1 - w * w ≤ exp (-(w * w)) := by linarith [add_one_le_exp (-(w * w))]
    have h3 : log (1 - exp (-w)) < -4 - w * w := by
      rw [log_lt_iff_lt_exp p, show -4 - w * w = -4 + -(w * w) by ring, exp_add]
      exact h1.trans_le (mul_le_mul_of_nonneg_left h2 w0.le)
    rw [cutPart, ← hw]; linarith
  linarith

/-- With the coefficient 0 `ℓ < 1.3`. -/
lemma three_one_zero (u : ℝ) : three 1 u 0 < 1.3 := by
  have h := level_one u
  have q := mul_pos (exp_pos (-4)) (exp_pos u)
  rw [three_one, add_zero, sub_zero, cutPart]
  unfold level at h; linarith

/-- At the shape 1 there is a highest point `(u, γ)`, and `γ` is not 0. -/
lemma three_one_best : ∃ u g, g ≠ 0 ∧ ∀ u' g', three 1 u' g' ≤ three 1 u g := by
  -- what is as good as (0, 4) is in one closed and bounded set
  have far : ∀ u g, 2 ≤ three 1 u g → u ∈ Icc (-4 : ℝ) 3 ∧ g ∈ Icc (-30 : ℝ) 30 := fun u g h => by
    have key : ∀ g, 0 ≤ g → 2 ≤ three 1 u g → u ∈ Icc (-4 : ℝ) 3 ∧ g ≤ 30 := fun g hg h => by
      by_contra hno
      have : (1 : ℝ) < 1 / 10 ∨ 4 < (1 : ℝ) ∨ u < -4 ∨ 3 < u ∨ 30 < g := by
        by_contra hc; push Not at hc
        exact hno ⟨⟨hc.2.2.1, hc.2.2.2.1⟩, hc.2.2.2.2⟩
      linarith [three_far one_pos hg this]
    rcases le_total 0 g with hg | hg
    · obtain ⟨a, b⟩ := key g hg h; exact ⟨a, by linarith, b⟩
    · obtain ⟨a, b⟩ := key (-g) (by linarith) (by rwa [three_symm]); exact ⟨a, by linarith, by linarith⟩
  have cont : Continuous fun q : ℝ × ℝ => three 1 q.1 q.2 := continuous_iff_continuousAt.2 fun q => by
    have a : ContinuousAt (fun q : ℝ × ℝ × ℝ => three q.1 q.2.1 q.2.2) (1, q.1, q.2) := three_continuous one_pos
    have b : ContinuousAt (fun q : ℝ × ℝ => ((1 : ℝ), q.1, q.2)) q := by fun_prop
    exact ContinuousAt.comp (g := fun q : ℝ × ℝ × ℝ => three q.1 q.2.1 q.2.2) (f := fun q : ℝ × ℝ => ((1 : ℝ), q.1, q.2)) (x := q) a b
  obtain ⟨q, -, hq⟩ := ((isCompact_Icc (a := (-4 : ℝ)) (b := 3)).prod (isCompact_Icc (a := (-30 : ℝ)) (b := 30))).exists_isMaxOn ⟨(0, 4), by constructor <;> constructor <;> norm_num⟩ cont.continuousOn
  have h0 : 2 < three 1 q.1 q.2 := three_one_point.trans_le (hq (show ((0 : ℝ), (4 : ℝ)) ∈ _ by constructor <;> constructor <;> norm_num))
  refine ⟨q.1, q.2, fun hz => ?_, fun u' g' => ?_⟩
  · rw [hz] at h0; linarith [three_one_zero q.1]
  · by_cases h : 2 ≤ three 1 u' g'
    · obtain ⟨a, b⟩ := far u' g' h; exact hq (show (u', g') ∈ _ from ⟨a, b⟩)
    · push Not at h; linarith

/-- **Theorem 5** of ph_one_curve.rst: three failures and one numeric covariate, of full rank. At the shape 1 the log-likelihood has two highest points, with the coefficients `γ` and `-γ`, `γ ≠ 0`. -/
theorem two_highest_held : (∀ r ∈ threeFailures, r.row.Legal) ∧ FullRank threeFailures ∧ ∃ u g : ℝ, g ≠ 0 ∧ Highest (linLik threeFailures 1) univ (u, ![g]) ∧ Highest (linLik threeFailures 1) univ (u, ![-g]) := by
  obtain ⟨u, g, hg, h⟩ := three_one_best
  refine ⟨threeFailures_legal, threeFailures_fullRank, u, g, hg, ⟨trivial, fun k _ => ?_⟩, ⟨trivial, fun k _ => ?_⟩⟩
  · rw [linLik_three one_pos, linLik_three one_pos]; exact h _ _
  · rw [linLik_three one_pos, linLik_three one_pos]
    show _ ≤ three 1 u (-g)
    rw [three_symm]; exact h _ _

/-! ## Theorem 6a (c) -/

/-- The three failures, with 0 for `q` further covariates, and for each of these one failure at 1, without a window, that has 1 for it and 0 for the others. -/
noncomputable def moreGroups (q : ℕ) : List (PHRow (q + 1)) :=
  (threeFailures.map fun r => ⟨r.row, vecCons (r.z 0) 0⟩) ++ List.ofFn fun j : Fin q => ⟨⟨.failedAt 1, 0, ⊤, 1⟩, Pi.single j.succ 1⟩

/-- `ℓ` is that of the three failures, and `s - e^s` for each further one, `s` its log rate. -/
lemma linLik_more {q : ℕ} (k : ℝ × (Fin (q + 1) → ℝ)) : linLik (moreGroups q) 1 k = three 1 k.1 (k.2 0) + ∑ j : Fin q, ((k.1 + k.2 j.succ) - exp (k.1 + k.2 j.succ)) := by
  have one : ∀ s : ℝ, Row.inLogRate ⟨.failedAt 1, 0, ⊤, 1⟩ 1 s = s - exp s := fun s => by
    simp only [Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance]
    rw [log_dens_scaleAt one_pos (exp_pos s) one_pos, log_between_scaleAt one_pos (exp_pos s) le_rfl (WithTop.coe_lt_top 0)]
    simp [gap, logMass]
  rw [linLik, moreGroups, List.map_append, List.sum_append, List.map_map]
  congr 1
  · have := linLik_three one_pos (k.1, ![k.2 0])
    rw [linLik] at this
    simp only [Matrix.cons_val_zero] at this
    rw [← this]
    refine congrArg List.sum (List.map_congr_left fun r _ => ?_)
    have e : k.2 ⬝ᵥ vecCons (r.z 0) (0 : Fin q → ℝ) = ![k.2 0] ⬝ᵥ r.z := by simp [dotProduct, Fin.sum_univ_succ]
    simp only [Function.comp, e]
  · rw [List.map_ofFn, List.sum_ofFn]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [Function.comp, one, dotProduct_single, mul_one]

/-- **Theorem 6a (c)** of ph_one_curve.rst: for each number `p = q + 1` of covariates there are data of full rank with `p + 2` different values of them, one more than the `p + 1` coefficients, and two highest points at one shape. -/
theorem two_highest_more_groups (q : ℕ) : (∀ r ∈ moreGroups q, r.row.Legal) ∧ FullRank (moreGroups q) ∧ {z | ∃ r ∈ moreGroups q, r.z = z}.ncard = (q + 1) + 2 ∧
    ∃ k k' : ℝ × (Fin (q + 1) → ℝ), k ≠ k' ∧ Highest (linLik (moreGroups q) 1) univ k ∧ Highest (linLik (moreGroups q) 1) univ k' := by
  have mem : ∀ r, r ∈ moreGroups q ↔ (∃ r' ∈ threeFailures, r = ⟨r'.row, vecCons (r'.z 0) 0⟩) ∨ ∃ j : Fin q, r = ⟨⟨.failedAt 1, 0, ⊤, 1⟩, Pi.single j.succ 1⟩ := fun r => by
    simp only [moreGroups, List.mem_append, List.mem_map, List.mem_ofFn, eq_comm]
  have m3 : ∀ r : PHRow 1, r ∈ threeFailures ↔ r = ⟨⟨.failedAt (exp (-4)), 0, (1 : ℝ), 1⟩, ![-1]⟩ ∨ r = ⟨⟨.failedAt (exp (-4)), 0, (1 : ℝ), 1⟩, ![1]⟩ ∨ r = ⟨⟨.failedAt 1, 0, ⊤, 1⟩, ![0]⟩ := fun r => by simp [threeFailures]
  refine ⟨fun r hr => ?_, fun c κ hk => ?_, ?_, ?_⟩
  · rcases (mem r).1 hr with ⟨r', h, rfl⟩ | ⟨j, rfl⟩
    · exact threeFailures_legal r' h
    · exact ⟨one_pos, le_rfl, one_pos, le_top⟩
  · have h0 := hk _ ((mem _).2 (.inl ⟨_, (m3 _).2 (.inr (.inr rfl)), rfl⟩)) trivial
    have h1 := hk _ ((mem _).2 (.inl ⟨_, (m3 _).2 (.inr (.inl rfl)), rfl⟩)) trivial
    have c0 : c = 0 := by simpa [dotProduct, Fin.sum_univ_succ] using h0
    subst c0
    refine ⟨rfl, funext fun j => ?_⟩
    refine Fin.cases ?_ (fun j => ?_) j
    · simpa [dotProduct, Fin.sum_univ_succ] using h1
    · have := hk _ ((mem _).2 (.inr ⟨j, rfl⟩)) trivial; simpa [dotProduct_single] using this
  · -- the values are `±e_0`, 0 and the other `e_j`
    have e : {z | ∃ r ∈ moreGroups q, r.z = z} = ((({Pi.single 0 (-1), 0} : Finset (Fin (q + 1) → ℝ)) ∪ Finset.univ.image fun j : Fin (q + 1) => (Pi.single j 1 : Fin (q + 1) → ℝ)) : Finset (Fin (q + 1) → ℝ)) := by
      have v : ∀ x : ℝ, vecCons x (0 : Fin q → ℝ) = Pi.single 0 x := fun x => funext fun j => by refine Fin.cases ?_ (fun j => ?_) j <;> simp
      ext z
      simp only [mem_ofPred_eq, mem, m3, Finset.coe_union, Finset.coe_insert, Finset.coe_singleton, Finset.coe_image, Finset.coe_univ, image_univ, mem_union, mem_insert_iff, mem_singleton_iff, mem_range]
      constructor
      · rintro ⟨r, ⟨r', rfl | rfl | rfl, rfl⟩ | ⟨j, rfl⟩, rfl⟩
        · left; left; exact v _
        · right; exact ⟨0, (v _).symm⟩
        · left; right; simp
        · right; exact ⟨j.succ, rfl⟩
      · rintro ((rfl | rfl) | ⟨j, rfl⟩)
        · exact ⟨_, .inl ⟨_, .inl rfl, rfl⟩, v _⟩
        · exact ⟨_, .inl ⟨_, .inr (.inr rfl), rfl⟩, by simp⟩
        · refine Fin.cases ⟨_, .inl ⟨_, .inr (.inl rfl), rfl⟩, v _⟩ (fun j => ⟨_, .inr ⟨j, rfl⟩, rfl⟩) j
    rw [e, Set.ncard_coe_finset, Finset.card_union_of_disjoint, Finset.card_image_of_injective, Finset.card_univ, Fintype.card_fin, Finset.card_pair]
    · omega
    · intro h; have := congrFun h 0; simp at this
    · intro i j h
      by_contra hne
      have := congrFun h i
      simp [Pi.single_eq_of_ne hne] at this
    · rw [Finset.disjoint_left]
      rintro z hz hz'
      obtain ⟨j, -, rfl⟩ := Finset.mem_image.1 hz'
      rcases Finset.mem_insert.1 hz with h | h
      · have := congrFun h j
        rw [Pi.single_eq_same] at this
        by_cases hj : j = 0
        · subst hj; simp at this; norm_num at this
        · rw [Pi.single_eq_of_ne hj] at this; exact one_ne_zero this
      · have := congrFun (Finset.mem_singleton.1 h) j; simp at this
  · obtain ⟨u, g, hg, h⟩ := three_one_best
    have top : ∀ s : ℝ, s - exp s ≤ -1 := fun s => by linarith [add_one_le_exp s]
    have best : ∀ g', (∀ u'' g'', three 1 u'' g'' ≤ three 1 u g') → Highest (linLik (moreGroups q) 1) univ (u, vecCons g' fun _ => -u) := fun g' h => by
      refine ⟨trivial, fun k _ => ?_⟩
      rw [linLik_more, linLik_more]
      refine add_le_add (h _ _) (Finset.sum_le_sum fun j _ => ?_)
      show _ ≤ (u + -u) - exp (u + -u)
      rw [add_neg_cancel, exp_zero]; linarith [top (k.1 + k.2 j.succ)]
    refine ⟨_, _, fun he => ?_, best g h, best (-g) fun u'' g'' => by rw [three_symm]; exact h _ _⟩
    have : g = -g := congrFun (congrArg Prod.snd he) 0
    exact hg (by linarith)

end Surpyval.PhOneCurveTwo

#print axioms Surpyval.PhOneCurveTwo.two_highest_held
#print axioms Surpyval.PhOneCurveTwo.two_highest_more_groups
