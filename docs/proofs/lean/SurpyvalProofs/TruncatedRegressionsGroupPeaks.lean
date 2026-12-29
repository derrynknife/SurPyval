import SurpyvalProofs.TruncatedRegressionsBump

/-!
# With late entry only: as many peaks as there are groups

Theorem 21 of `docs/proofs/truncated_regressions.rst` for the Weibull (the smallest value's law of the log of the age). Group `j` is the one of `TruncatedRegressionsBump.lean` with every log of an age multiplied by `c ^ j` and every weight by
`(eps / c) ^ j`.

`group_peaks`: for each `p` there are data on `p + 1` groups, coded by `p` covariates, with failures at known ages, units found failed and units still running, every unit came late and no window with an upper end, for which the likelihood of
`WeibullPH` has a highest point and `p + 1` peaks at least: strips of shapes that do not meet, each with a regression inside that is as high as any other of the closed strip, and higher than all at its two ends.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

/-- What the curve of one group is above its value at 0. -/
noncomputable def bumpRise (x : ℝ) : ℝ := bumpCurve x - bumpCurve 0

/-- The scales can be so far apart, and the weights fall so fast, that at the shapes that belong to one group the others hardly matter. -/
lemma far_apart {K : ℕ} (hK : 0 < K) : ∃ (w : ℕ → ℝ) (c b0 b b1 : ℝ), (∀ j, 0 < w j) ∧ 1 < c ∧ 0 < b0 ∧ b0 < b ∧ b < b1 ∧ (∀ J : ℕ, b1 / c ^ (J + 1) < b0 / c ^ J) ∧
    (∀ J < K, ∑ i ∈ Finset.range K, w i * bumpRise (b0 / c ^ J * c ^ i) < ∑ i ∈ Finset.range K, w i * bumpRise (b / c ^ J * c ^ i) ∧
      ∑ i ∈ Finset.range K, w i * bumpRise (b1 / c ^ J * c ^ i) < ∑ i ∈ Finset.range K, w i * bumpRise (b / c ^ J * c ^ i)) ∧ 0 < ∑ i ∈ Finset.range K, w i * bumpRise (b * c ^ i) := by
  obtain ⟨b0, b, b1, d, b00, b01, b11, d0, u0, u1, u2⟩ := bump_up
  obtain ⟨C, C0, hC⟩ := bump_line
  have b10 : 0 < b1 := by linarith
  have K1 : (1 : ℝ) ≤ K := by exact_mod_cast hK
  set tau := d / (4 * K) with htau
  have tau0 : 0 < tau := by positivity
  set M := C * (1 + b1) with hM
  have M0 : 0 ≤ M := by positivity
  set eps := min 1 (tau / (M + 1)) with heps
  have e0 : 0 < eps := lt_min one_pos (by positivity)
  have e1 : eps ≤ 1 := min_le_left _ _
  have eM : eps * M ≤ tau := by
    have : eps ≤ tau / (M + 1) := min_le_right _ _
    rw [le_div_iff₀ (by linarith)] at this
    nlinarith
  set eta := eps ^ K * tau / (b1 + 1) with heta
  have eta0 : 0 < eta := by positivity
  have etab : eta * b1 ≤ eps ^ K * tau := by
    rw [heta, div_mul_eq_mul_div, div_le_iff₀ (by linarith)]
    have : 0 < eps ^ K * tau := by positivity
    nlinarith
  obtain ⟨x0, x00, hx0⟩ := bump_flat eta0
  set c := b1 / x0 + b1 / b0 + 1 with hc
  have q1 : 0 < b1 / x0 := by positivity
  have q2 : 0 < b1 / b0 := by positivity
  have c1 : 1 < c := by linarith
  have c0 : 0 < c := by linarith
  have cx : b1 / c ≤ x0 := by
    rw [div_le_iff₀ c0]
    have : x0 * (b1 / x0) = b1 := by field_simp
    rw [hc]; nlinarith
  have cb : b1 / b0 < c := by linarith
  set w : ℕ → ℝ := fun j => (eps / c) ^ j with hw
  have w0 : ∀ j, 0 < w j := fun j => by positivity
  -- the other groups
  have other : ∀ J < K, ∀ i < K, i ≠ J → ∀ y, 0 < y → y ≤ b1 → |w i * bumpRise (y / c ^ J * c ^ i)| ≤ w J * tau := by
    intro J hJ i hi hne y y0 y1
    rw [abs_mul, abs_of_pos (w0 i)]
    rcases lt_or_gt_of_ne hne with h | h
    · obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_lt h
      have ey : y / c ^ (i + n + 1) * c ^ i = y / c ^ (n + 1) := by rw [add_assoc, pow_add]; field_simp
      have cn : c ≤ c ^ (n + 1) := le_self_pow₀ c1.le (Nat.succ_ne_zero n)
      have small : y / c ^ (n + 1) ≤ x0 := (div_le_div₀ b10.le y1 c0 cn).trans cx
      have k := hx0 _ (by positivity) small
      rw [ey]
      have ew : w (i + n + 1) = w i * (eps ^ (n + 1) / c ^ (n + 1)) := by simp only [hw]; rw [add_assoc, pow_add, div_pow eps c (n + 1)]
      rw [ew, mul_assoc]
      refine mul_le_mul_of_nonneg_left (k.trans ?_) (w0 i).le
      have e2 : eps ^ K ≤ eps ^ (n + 1) := pow_le_pow_of_le_one e0.le e1 (by omega)
      have k2 : eta * y ≤ eps ^ (n + 1) * tau := (mul_le_mul_of_nonneg_left y1 eta0.le).trans (etab.trans (mul_le_mul_of_nonneg_right e2 tau0.le))
      calc eta * (y / c ^ (n + 1)) = eta * y / c ^ (n + 1) := by ring
        _ ≤ eps ^ (n + 1) * tau / c ^ (n + 1) := div_le_div_of_nonneg_right k2 (by positivity)
        _ = _ := by ring
    · obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_lt h
      have ey : y / c ^ J * c ^ (J + n + 1) = y * c ^ (n + 1) := by rw [add_assoc, pow_add]; field_simp
      have cn : 1 ≤ c ^ (n + 1) := one_le_pow₀ c1.le
      have k := hC (y * c ^ (n + 1)) (by positivity)
      rw [ey]
      have ew : w (J + n + 1) = w J * (eps ^ (n + 1) / c ^ (n + 1)) := by simp only [hw]; rw [add_assoc, pow_add, div_pow eps c (n + 1)]
      rw [ew, mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ (w0 J).le
      have k2 : C * (1 + y * c ^ (n + 1)) ≤ M * c ^ (n + 1) := by
        rw [hM, mul_assoc]; refine mul_le_mul_of_nonneg_left ?_ C0
        have := mul_le_mul_of_nonneg_right y1 (show 0 ≤ c ^ (n + 1) by positivity)
        linarith
      have e2 : eps ^ (n + 1) ≤ eps := pow_le_of_le_one e0.le e1 (Nat.succ_ne_zero n)
      calc eps ^ (n + 1) / c ^ (n + 1) * |bumpRise (y * c ^ (n + 1))| ≤ eps ^ (n + 1) / c ^ (n + 1) * (M * c ^ (n + 1)) := mul_le_mul_of_nonneg_left (k.trans k2) (by positivity)
        _ = eps ^ (n + 1) * M := by field_simp
        _ ≤ eps * M := mul_le_mul_of_nonneg_right e2 M0
        _ ≤ tau := eM
  have total : ∀ J < K, ∀ y, 0 < y → y ≤ b1 → |∑ i ∈ Finset.range K, w i * bumpRise (y / c ^ J * c ^ i) - w J * bumpRise y| ≤ w J * (d / 4) := by
    intro J hJ y y0 y1
    rw [← Finset.add_sum_erase _ _ (Finset.mem_range.2 hJ), div_mul_cancel₀ _ (pow_pos c0 J).ne', add_sub_cancel_left]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun i hi => other J hJ i (Finset.mem_range.1 (Finset.mem_of_mem_erase hi)) (Finset.ne_of_mem_erase hi) y y0 y1).trans ?_)
    rw [Finset.sum_const, nsmul_eq_mul]
    have n : ((Finset.range K).erase J).card ≤ K := (Finset.card_erase_le).trans (by rw [Finset.card_range])
    have n : (((Finset.range K).erase J).card : ℝ) ≤ K := Nat.cast_le.2 n
    calc _ ≤ (K : ℝ) * (w J * tau) := mul_le_mul_of_nonneg_right n (mul_nonneg (w0 J).le tau0.le)
      _ = _ := by rw [htau]; field_simp
  refine ⟨w, c, b0, b, b1, w0, c1, b00, b01, b11, fun J => ?_, fun J hJ => ?_, ?_⟩
  · rw [pow_succ, div_lt_div_iff₀ (by positivity) (by positivity)]
    rw [div_lt_iff₀ b00] at cb
    have := mul_lt_mul_of_pos_right cb (pow_pos c0 J)
    calc _ < c * b0 * c ^ J := this
      _ = _ := by ring
  · have t := (abs_le.1 (total J hJ b (by linarith) b11.le)).1
    have t0 := (abs_le.1 (total J hJ b0 b00 (by linarith))).2
    have t1 := (abs_le.1 (total J hJ b1 b10 le_rfl)).2
    have wd := mul_pos (w0 J) d0
    have v0 := mul_le_mul_of_nonneg_left (show bumpRise b0 ≤ bumpRise b - d by unfold bumpRise; linarith) (w0 J).le
    have v1 := mul_le_mul_of_nonneg_left (show bumpRise b1 ≤ bumpRise b - d by unfold bumpRise; linarith) (w0 J).le
    rw [mul_sub] at v0 v1
    constructor <;> linarith
  · have t := (abs_le.1 (total 0 hK b (by linarith) b11.le)).1
    simp only [pow_zero, div_one] at t
    have wd := mul_pos (w0 0) d0
    have v := mul_le_mul_of_nonneg_left (show d ≤ bumpRise b by unfold bumpRise; linarith) (w0 0).le
    linarith

/-! ## The regression -/

/-- The covariates of group `j`: 0 for the first, and one of them 1 for each other. -/
noncomputable def groupZ {p : ℕ} : Fin (p + 1) → Fin p → ℝ := Fin.cases 0 fun i => Pi.single i 1

lemma groupZ_injective {p : ℕ} : Function.Injective (groupZ (p := p)) := by
  intro i j
  refine Fin.cases ?_ (fun i => ?_) i <;> refine Fin.cases ?_ (fun j => ?_) j
  · intro _; rfl
  · intro h
    have := congrFun h j
    simp [groupZ] at this
  · intro h
    have := congrFun h i
    simp [groupZ] at this
  · intro h
    by_contra hn
    have := congrFun h i
    simp only [groupZ, Fin.cases_succ, Pi.single_eq_same] at this
    rw [Pi.single_eq_of_ne (fun e => hn (by rw [e]))] at this
    exact one_ne_zero this

/-- Each group can have any number. -/
lemma groupZ_free {p : ℕ} (m : Fin (p + 1) → ℝ) : ∃ k : ℝ × (Fin p → ℝ), ∀ j, k.1 + k.2 ⬝ᵥ groupZ j = m j := by
  refine ⟨(m 0, fun i => m i.succ - m 0), fun j => ?_⟩
  refine Fin.cases ?_ (fun i => ?_) j
  · simp [groupZ]
  · simp [groupZ]

/-- All groups. -/
noncomputable def manyGroups (p : ℕ) (w : ℕ → ℝ) (c : ℝ) : List (PHRow p) := (List.finRange (p + 1)).flatMap fun j : Fin (p + 1) => bumpRows (w j) (c ^ (j : ℕ)) (groupZ j)

lemma mem_manyGroups {p : ℕ} {w : ℕ → ℝ} {c : ℝ} {r : PHRow p} : r ∈ manyGroups p w c ↔ ∃ j : Fin (p + 1), r ∈ bumpRows (w j) (c ^ (j : ℕ)) (groupZ j) := by simp [manyGroups]

/-- Each group has a failure at a known age, units found failed and units still running. -/
lemma manyGroups_kinds {p : ℕ} {w : ℕ → ℝ} {c : ℝ} (j : Fin (p + 1)) : (∃ r ∈ manyGroups p w c, r.z = groupZ j ∧ ∃ x, r.row.seen = .failedAt x) ∧ (∃ r ∈ manyGroups p w c, r.z = groupZ j ∧ ∃ x, r.row.seen = .failedBy x) ∧
    ∃ r ∈ manyGroups p w c, r.z = groupZ j ∧ ∃ x, r.row.seen = .running x := by
  refine ⟨⟨⟨⟨.failedAt (exp (3 * c ^ (j : ℕ))), 1, ⊤, w j⟩, groupZ j⟩, mem_manyGroups.2 ⟨j, by simp [bumpRows]⟩, rfl, _, rfl⟩,
    ⟨⟨⟨.failedBy (exp (5 * c ^ (j : ℕ))), 1, ⊤, w j * bumpA⟩, groupZ j⟩, mem_manyGroups.2 ⟨j, by simp [bumpRows]⟩, rfl, _, rfl⟩,
    ⟨⟨⟨.running (exp (4 * c ^ (j : ℕ))), exp (2 * c ^ (j : ℕ)), ⊤, w j * 4.5⟩, groupZ j⟩, mem_manyGroups.2 ⟨j, by simp [bumpRows]⟩, rfl, _, rfl⟩⟩

lemma allAdds_flatMap {p : ℕ} {α : Type*} (l : List α) (f : α → List (PHRow p)) (e : ℝ × ℝ × (Fin p → ℝ)) : allAdds (l.flatMap f) e = (l.map fun j => allAdds (f j) e).sum := by
  induction l with
  | nil => simp [allAdds]
  | cons a l ih =>
    rw [List.flatMap_cons, List.map_cons, List.sum_cons, ← ih]
    simp only [allAdds, List.map_append, List.sum_append]

/-- What does not change with the shape. -/
noncomputable def groupsConst (p : ℕ) (w : ℕ → ℝ) (c : ℝ) : ℝ := ∑ j : Fin (p + 1), w j * (bumpCurve 0 + (3 - 3 * c ^ (j : ℕ) - log (c ^ (j : ℕ))))

section
variable {p : ℕ} {w : ℕ → ℝ} {c : ℝ} (hw : ∀ j, 0 < w j) (hc : 0 < c)
include hw hc

lemma manyGroups_legal : (∀ r ∈ manyGroups p w c, r.row.Legal) ∧ (∀ r ∈ manyGroups p w c, 0 < r.row.l) ∧ (∀ r ∈ manyGroups p w c, r.row.r = ⊤) := by
  refine ⟨fun r hr => ?_, fun r hr => ?_, fun r hr => ?_⟩ <;> obtain ⟨j, hj⟩ := mem_manyGroups.1 hr
  · exact (bumpRows_legal (hw j) (pow_pos hc _) _).1 r hj
  · exact ((bumpRows_legal (hw j) (pow_pos hc _) _).2 r hj).1
  · exact ((bumpRows_legal (hw j) (pow_pos hc _) _).2 r hj).2.1

lemma manyGroups_names : NamesGroups (manyGroups p w c) ∧ (∀ r ∈ manyGroups p w c, ∃ r' ∈ manyGroups p w c, r'.z = r.z ∧ r'.row.StartsInside) ∧ ∀ r ∈ manyGroups p w c, ∃ r' ∈ manyGroups p w c, r'.z = r.z ∧ r'.row.EndsOpen := by
  have zz : ∀ r ∈ manyGroups p w c, ∃ j : Fin (p + 1), r.z = groupZ j := fun r hr => by
    obtain ⟨j, hj⟩ := mem_manyGroups.1 hr
    exact ⟨j, ((bumpRows_legal (hw j) (pow_pos hc _) _).2 r hj).2.2⟩
  have one : ∀ j : Fin (p + 1), (⟨⟨.failedAt (exp (3 * c ^ (j : ℕ))), 1, ⊤, w j⟩, groupZ j⟩ : PHRow p) ∈ manyGroups p w c := fun j => mem_manyGroups.2 ⟨j, by simp [bumpRows]⟩
  refine ⟨fun f => ?_, fun r hr => ?_, fun r hr => ?_⟩
  · obtain ⟨k, hk⟩ := groupZ_free fun j : Fin (p + 1) => f (groupZ j)
    refine ⟨k.1, k.2, fun r hr => ?_⟩
    obtain ⟨j, hj⟩ := zz r hr
    rw [hj]; exact hk j
  · obtain ⟨j, hj⟩ := zz r hr
    exact ⟨_, one j, hj.symm, one_lt_exp_iff.2 (by have := pow_pos hc (j : ℕ); linarith)⟩
  · obtain ⟨j, hj⟩ := zz r hr
    exact ⟨_, one j, hj.symm, WithTop.coe_lt_top _, rfl⟩

/-- The curve of all groups is the sum of theirs, each at its own scale. -/
lemma manyGroups_curve {x : ℝ} (hx : 0 ≤ x) : curveAt (manyGroups p w c) x = ∑ i ∈ Finset.range (p + 1), w i * bumpRise (x * c ^ i) + groupsConst p w c := by
  obtain ⟨h1, h2, h3⟩ := manyGroups_legal (p := p) hw hc
  have adds : ∀ k : ℝ × (Fin p → ℝ), allAdds (manyGroups p w c) (x, k) = ∑ j : Fin (p + 1), w j * (bumpLik (x * c ^ (j : ℕ)) (k.1 + k.2 ⬝ᵥ groupZ j + log (c ^ (j : ℕ))) + (3 - 3 * c ^ (j : ℕ) - log (c ^ (j : ℕ)))) := fun k => by
    unfold manyGroups
    rw [allAdds_flatMap, Fin.sum_univ_def]
    exact congrArg List.sum (List.map_congr_left fun j _ => bumpRows_adds _ (pow_pos hc _) _ _ _)
  have right : ∑ i ∈ Finset.range (p + 1), w i * bumpRise (x * c ^ i) + groupsConst p w c = ∑ j : Fin (p + 1), w j * (bumpCurve (x * c ^ (j : ℕ)) + (3 - 3 * c ^ (j : ℕ) - log (c ^ (j : ℕ)))) := by
    rw [← Fin.sum_univ_eq_sum_range (fun i => w i * bumpRise (x * c ^ i)), groupsConst, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    unfold bumpRise; ring
  have pos : ∀ j : Fin (p + 1), 0 ≤ x * c ^ (j : ℕ) := fun j => mul_nonneg hx (pow_pos hc _).le
  rw [right]
  refine le_antisymm (ciSup_le fun k => ?_) (le_of_forall_pos_le_add fun e he => ?_)
  · rw [adds]
    exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (add_le_add (bumpLik_le (pos j) _) le_rfl) (hw j).le
  · set S := ∑ j : Fin (p + 1), w j with hS
    have S0 : 0 < S := Finset.sum_pos (fun j _ => hw j) Finset.univ_nonempty
    choose m hm using fun j : Fin (p + 1) => bump_near (x * c ^ (j : ℕ)) (div_pos he S0)
    obtain ⟨k, hk⟩ := groupZ_free fun j : Fin (p + 1) => m j - log (c ^ (j : ℕ))
    have k1 := le_curveAt h1 hx (fun r hr => Or.inl (h2 r hr)) k
    rw [adds] at k1
    refine le_trans ?_ (add_le_add k1 le_rfl)
    have : ∑ j : Fin (p + 1), w j * (bumpCurve (x * c ^ (j : ℕ)) + (3 - 3 * c ^ (j : ℕ) - log (c ^ (j : ℕ)))) ≤ ∑ j : Fin (p + 1), (w j * (bumpLik (x * c ^ (j : ℕ)) (k.1 + k.2 ⬝ᵥ groupZ j + log (c ^ (j : ℕ))) + (3 - 3 * c ^ (j : ℕ) - log (c ^ (j : ℕ)))) + w j * (e / S)) := by
      refine Finset.sum_le_sum fun j _ => ?_
      rw [← mul_add]
      refine mul_le_mul_of_nonneg_left ?_ (hw j).le
      rw [hk j, sub_add_cancel]; linarith [hm j]
    rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← hS, mul_div_cancel₀ _ S0.ne'] at this
    exact this

/-- On a strip of shapes above 0 whose ends are lower than some shape inside, some regression is as high as all others of the closed strip, and higher than all at its ends. -/
lemma strip_peak {b0 b b1 : ℝ} (h0 : 0 < b0) (h01 : b0 < b) (h11 : b < b1) (u0 : curveAt (manyGroups p w c) b0 < curveAt (manyGroups p w c) b) (u1 : curveAt (manyGroups p w c) b1 < curveAt (manyGroups p w c) b) :
    ∃ a s g, 0 < a ∧ b0 < s ∧ s < b1 ∧ (∀ a' s' g', 0 < a' → b0 ≤ s' → s' ≤ b1 → phLogLik (manyGroups p w c) a' s' g' ≤ phLogLik (manyGroups p w c) a s g) ∧
      ∀ a' s' g', 0 < a' → s' = b0 ∨ s' = b1 → phLogLik (manyGroups p w c) a' s' g' < phLogLik (manyGroups p w c) a s g := by
  obtain ⟨h1, h2, h3⟩ := manyGroups_legal (p := p) hw hc
  obtain ⟨n1, n2, n3⟩ := manyGroups_names (p := p) hw hc
  have cont : ContinuousOn (curveAt (manyGroups p w c)) (Icc b0 b1) := fun x hx => by
    have x0 : 0 < x := h0.trans_le hx.1
    have k := curveAt_continuous h1 x0.le fun r hr => Or.inr x0
    rw [(isOpen_Ioi (a := (0 : ℝ))).nhdsWithin_eq x0] at k
    exact ContinuousAt.continuousWithinAt k
  obtain ⟨s, hs, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨b, h01.le, h11.le⟩ cont
  have top : curveAt (manyGroups p w c) b ≤ curveAt (manyGroups p w c) s := hmax ⟨h01.le, h11.le⟩
  have s0 : 0 < s := h0.trans_le hs.1
  obtain ⟨a, g, ha, hbest⟩ := (best_at_shape_iff h1 n1 n2 s0).2 fun r hr => Or.inl (n3 r hr)
  have value : curveAt (manyGroups p w c) s ≤ phLogLik (manyGroups p w c) a s g := by rw [curveAt_eq h1 s0]; exact shapeBest_le fun a' g' ha' => hbest a' g' ha'
  have below : ∀ a' s' g', 0 < a' → 0 < s' → phLogLik (manyGroups p w c) a' s' g' ≤ curveAt (manyGroups p w c) s' := fun a' s' g' ha' hs' => by
    rw [phLogLik_eq_adds' h1 g' ha' hs']; exact le_curveAt h1 hs'.le (fun r hr => Or.inr hs') _
  refine ⟨a, s, g, ha, lt_of_le_of_ne hs.1 fun e => ?_, lt_of_le_of_ne hs.2 fun e => ?_, fun a' s' g' ha' k0 k1 => ?_, fun a' s' g' ha' he => ?_⟩
  · rw [← e] at top; exact absurd top (not_le.2 u0)
  · rw [e] at top; exact absurd top (not_le.2 u1)
  · exact (below a' s' g' ha' (h0.trans_le k0)).trans ((hmax ⟨k0, k1⟩).trans value)
  · rcases he with rfl | rfl
    · exact (below a' _ g' ha' h0).trans_lt (u0.trans_le (top.trans value))
    · exact (below a' _ g' ha' (h0.trans (h01.trans h11))).trans_lt (u1.trans_le (top.trans value))

end

/-- **Theorem 21** of truncated_regressions.rst: with late entry only, as many peaks as there are groups, and a best answer. The groups are `p + 1`, coded by `p` covariates. The strips of shapes `(lo J, hi J)` do not meet. -/
theorem group_peaks (p : ℕ) : ∃ rows : List (PHRow p), (∀ r ∈ rows, r.row.Legal) ∧ (∀ r ∈ rows, 0 < r.row.l ∧ r.row.r = ⊤) ∧
    (∃ z : Fin (p + 1) → Fin p → ℝ, Function.Injective z ∧ (∀ r ∈ rows, ∃ j, r.z = z j) ∧ ∀ j, (∃ r ∈ rows, r.z = z j ∧ ∃ x, r.row.seen = .failedAt x) ∧ (∃ r ∈ rows, r.z = z j ∧ ∃ x, r.row.seen = .failedBy x) ∧
      ∃ r ∈ rows, r.z = z j ∧ ∃ x, r.row.seen = .running x) ∧
    (∃ a b g, IsPHBest rows a b g) ∧
    ∃ lo hi : ℕ → ℝ, (∀ J, 0 < lo J ∧ lo J < hi J ∧ hi (J + 1) < lo J) ∧ ∀ J < p + 1, ∃ a b g, 0 < a ∧ lo J < b ∧ b < hi J ∧
      (∀ a' b' g', 0 < a' → lo J ≤ b' → b' ≤ hi J → phLogLik rows a' b' g' ≤ phLogLik rows a b g) ∧ ∀ a' b' g', 0 < a' → b' = lo J ∨ b' = hi J → phLogLik rows a' b' g' < phLogLik rows a b g := by
  obtain ⟨w, c, b0, b, b1, hw, c1, b00, b01, b11, apart, hJ, hup⟩ := far_apart (Nat.succ_pos p)
  have hc : 0 < c := by linarith
  obtain ⟨h1, h2, h3⟩ := manyGroups_legal (p := p) hw hc
  obtain ⟨n1, n2, n3⟩ := manyGroups_names (p := p) hw hc
  have no_rule : ¬RuleExplains (manyGroups p w c) := bumpRows_no_rule (pow_pos hc ((0 : Fin (p + 1)) : ℕ)) (groupZ 0) fun r hr => mem_manyGroups.2 ⟨0, hr⟩
  refine ⟨manyGroups p w c, h1, fun r hr => ⟨h2 r hr, h3 r hr⟩, ⟨groupZ, groupZ_injective, fun r hr => ?_, manyGroups_kinds⟩, ?_,
    fun J => b0 / c ^ J, fun J => b1 / c ^ J, fun J => ⟨div_pos b00 (pow_pos hc J), div_lt_div_of_pos_right (by linarith) (pow_pos hc J), apart J⟩, fun J hJK => ?_⟩
  · obtain ⟨j, hj⟩ := mem_manyGroups.1 hr
    exact ⟨j, ((bumpRows_legal (hw j) (pow_pos hc _) _).2 r hj).2.2⟩
  · -- the highest point
    refine (late_groups_best_iff h1 h2 n1 n2).2 ?_
    obtain ⟨s, hs, hmax⟩ := curveAt_highest h1 h2 no_rule
    refine ⟨s, lt_of_le_of_ne hs fun e => ?_, hmax, fun r hr => Or.inl (n3 r hr)⟩
    have k := hmax b (by linarith)
    rw [← e, manyGroups_curve hw hc (by linarith), manyGroups_curve hw hc le_rfl] at k
    have z : ∑ i ∈ Finset.range (p + 1), w i * bumpRise (0 * c ^ i) = 0 := Finset.sum_eq_zero fun i _ => by rw [zero_mul]; unfold bumpRise; ring
    rw [z] at k
    linarith
  · have pj := pow_pos hc J
    obtain ⟨k0, k1⟩ := hJ J hJK
    refine strip_peak hw hc (b := b / c ^ J) (div_pos b00 pj) (div_lt_div_of_pos_right b01 pj) (div_lt_div_of_pos_right b11 pj) ?_ ?_
    · rw [manyGroups_curve hw hc (div_pos b00 pj).le, manyGroups_curve hw hc (div_pos (b00.trans b01) pj).le]; linarith
    · rw [manyGroups_curve hw hc (div_pos (b00.trans (b01.trans b11)) pj).le, manyGroups_curve hw hc (div_pos (b00.trans b01) pj).le]; linarith

#print axioms group_peaks

end Surpyval
