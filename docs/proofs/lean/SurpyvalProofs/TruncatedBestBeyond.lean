import SurpyvalProofs.TruncatedBestHazards

/-!
# Where `D > 0` is not needed: Theorem 7b

`docs/proofs/truncated.rst`, Theorem 7b, by the page's two sets of data. In each the page's `D` is below 0, no single time explains every row, and a member is above the
best constant hazard, so there is a highest point.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedBestBeyond

open TruncatedDefinitions TruncatedRates TruncatedLosses TruncatedOneTime TruncatedLateRatio TruncatedBestLate TruncatedBestHazards

/-- One failure at 0.2, seen from 0, and ten failures at 5, seen from 3. -/
noncomputable def twoEntries : Fin 2 → LineRow := ![⟨.at (1 / 5 : ℝ), (0 : ℝ), ⊤, 1⟩, ⟨.at (5 : ℝ), (3 : ℝ), ⊤, 10⟩]

/-- Fifteen failures at 1 and one unit still running at 10, all seen from 0. -/
noncomputable def oneEntry : Fin 2 → LineRow := ![⟨.at (1 : ℝ), (0 : ℝ), ⊤, 15⟩, ⟨.within (10 : ℝ) ⊤, (0 : ℝ), ⊤, 1⟩]

lemma twoEntries_late : Late twoEntries := fun i => by
  fin_cases i
  · exact ⟨0, 1 / 5, by norm_num, by simp [twoEntries], by simp [twoEntries], by simp [twoEntries], Or.inl (by simp [twoEntries])⟩
  · exact ⟨3, 5, by norm_num, by simp [twoEntries], by simp [twoEntries], by simp [twoEntries], Or.inl (by simp [twoEntries])⟩

lemma oneEntry_late : Late oneEntry := fun i => by
  fin_cases i
  · exact ⟨0, 1, by norm_num, by simp [oneEntry], by simp [oneEntry], by simp [oneEntry], Or.inl (by simp [oneEntry])⟩
  · exact ⟨0, 10, by norm_num, by simp [oneEntry], by simp [oneEntry], by simp [oneEntry], Or.inr (by simp [oneEntry])⟩

lemma twoEntries_apart : ¬∃ t : ℝ, Explains twoEntries t := by
  rintro ⟨t, ht⟩
  have h := explains_iff.mp ht
  have h0 := (h 0).2 (by simp [twoEntries, LineRow.stops])
  have h1 := (h 1).1 (by simp only [twoEntries, LineRow.starts, Matrix.cons_val_one, Matrix.cons_val_zero]; exact EReal.coe_lt_coe_iff.mpr (by norm_num))
  simp only [twoEntries, LineRow.stops, LineRow.starts, Matrix.cons_val_one, Matrix.cons_val_zero, EReal.coe_le_coe_iff] at h0 h1
  linarith

lemma oneEntry_apart : ¬∃ t : ℝ, Explains oneEntry t := by
  rintro ⟨t, ht⟩
  have h := explains_iff.mp ht
  have h0 := (h 0).2 (EReal.coe_lt_top 1)
  have h1 := (h 1).1 (by simp only [oneEntry, LineRow.starts, Matrix.cons_val_one, Matrix.cons_val_zero]; exact EReal.coe_lt_coe_iff.mpr (by norm_num))
  simp only [oneEntry, LineRow.stops, LineRow.starts, Matrix.cons_val_one, Matrix.cons_val_zero, EReal.coe_le_coe_iff] at h0 h1
  linarith

lemma twoEntries_sums : fails twoEntries = 11 ∧ time twoEntries = 101 / 5 := by
  constructor
  · rw [fails, Fin.sum_univ_two, failed_at (p := 1 / 5) (by simp [twoEntries]), failed_at (p := 5) (by simp [twoEntries])]; simp [twoEntries]; norm_num
  · rw [time, Fin.sum_univ_two]; simp only [watched, twoEntries, LineRow.starts, Matrix.cons_val_one, Matrix.cons_val_zero, EReal.toReal_coe]; norm_num

lemma oneEntry_sums : fails oneEntry = 15 ∧ time oneEntry = 25 := by
  constructor
  · rw [fails, Fin.sum_univ_two, failed_at (p := 1) (by simp [oneEntry]), failed_within (p := (10 : ℝ)) (q := ⊤) (by simp [oneEntry])]; simp [oneEntry]
  · rw [time, Fin.sum_univ_two]; simp only [watched, oneEntry, LineRow.starts, Matrix.cons_val_one, Matrix.cons_val_zero, EReal.toReal_coe]; norm_num

/-- Of `e^x`, `x` in `[0, 1]`. -/
lemma exp_between {x lo hi : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) (hl : lo ≤ ∑ i ∈ Finset.range 8, x ^ i / (i.factorial : ℝ)) (hh : (∑ i ∈ Finset.range 8, x ^ i / (i.factorial : ℝ)) + x ^ 8 * 9 / (40320 * 8) ≤ hi) :
    lo ≤ exp x ∧ exp x ≤ hi := by
  refine ⟨hl.trans (sum_le_exp_of_nonneg h0 8), (exp_bound' h0 h1 (n := 8) (by norm_num)).trans (le_trans (le_of_eq ?_) hh)⟩
  norm_num [Nat.factorial]

/-- `D` of the first data is about -0.155. -/
lemma twoEntries_tilt : tilt twoEntries (rate twoEntries) < 0 := by
  obtain ⟨e1, e2⟩ := twoEntries_sums
  have hH : rate twoEntries = 55 / 101 := by rw [rate, e1, e2]; norm_num
  obtain ⟨x1, x2⟩ := exp_between (x := 11 / 101) (lo := 1115 / 1000) (hi := 11151 / 10000) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial]) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  rw [hH, tilt, Fin.sum_univ_two, tiltRow, tiltRow, failed_at (p := 1 / 5) (by simp [twoEntries]), failed_at (p := 5) (by simp [twoEntries])]
  simp only [twoEntries, LineRow.starts, Matrix.cons_val_one, Matrix.cons_val_zero, EReal.toReal_coe]
  -- all are powers of `u = exp (-11 / 101)`
  set u := exp (-(11 / 101 : ℝ)) with hu
  have a1 : exp (-(55 / 101 * (0 : ℝ))) = 1 := by simp
  have a2 : exp (-(55 / 101 * (1 / 5 : ℝ))) = u := by rw [hu]; congr 1; norm_num
  have a3 : exp (-(55 / 101 * (3 : ℝ))) = u ^ 15 := by rw [hu, ← exp_natCast_mul]; congr 1; norm_num
  have a4 : exp (-(55 / 101 * (5 : ℝ))) = u ^ 25 := by rw [hu, ← exp_natCast_mul]; congr 1; norm_num
  rw [a1, a2, a3, a4]
  have eu : u = (exp (11 / 101))⁻¹ := by rw [hu, exp_neg]
  have lo : 10000 / 11151 ≤ u := by rw [eu, le_inv_comm₀ (by norm_num) (exp_pos _)]; norm_num; linarith
  have hi : u ≤ 1000 / 1115 := by rw [eu, inv_le_comm₀ (exp_pos _) (by norm_num)]; norm_num; linarith
  have u0 : 0 < u := exp_pos _
  have p15 : u ^ 15 ≤ (1000 / 1115) ^ 15 := pow_le_pow_left₀ u0.le hi 15
  have p25 : (10000 / 11151 : ℝ) ^ 25 ≤ u ^ 25 := pow_le_pow_left₀ (by norm_num) lo 25
  have n1 : (1000 / 1115 : ℝ) ^ 15 ≤ 1955 / 10000 := by norm_num
  have n2 : (655 / 10000 : ℝ) ≤ (10000 / 11151) ^ 25 := by norm_num
  linarith

/-- `D` of the second data is about -0.467. -/
lemma oneEntry_tilt : tilt oneEntry (rate oneEntry) < 0 := by
  obtain ⟨e1, e2⟩ := oneEntry_sums
  have hH : rate oneEntry = 3 / 5 := by rw [rate, e1, e2]; norm_num
  obtain ⟨-, x2⟩ := exp_between (x := 3 / 5) (lo := 0) (hi := 183 / 100) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial]) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  rw [hH, tilt, Fin.sum_univ_two, tiltRow, tiltRow, failed_at (p := 1) (by simp [oneEntry]), failed_within (p := (10 : ℝ)) (q := ⊤) (by simp [oneEntry])]
  simp only [oneEntry, LineRow.starts, Matrix.cons_val_one, Matrix.cons_val_zero, EReal.toReal_coe, mul_zero, neg_zero, exp_zero, mul_one]
  have lo : 100 / 183 ≤ exp (-(3 / 5 : ℝ)) := by rw [exp_neg, le_inv_comm₀ (by norm_num) (exp_pos _)]; norm_num; linarith
  have := exp_pos (-(3 / 5 * 10 : ℝ))
  linarith

/-- The member `a = 2`, `b = -10` is above the best constant hazard: about -15.66 against -17.69. -/
lemma twoEntries_member : bestConstant twoEntries ≤ logistic.lik twoEntries 2 (-10) := by
  obtain ⟨e1, e2⟩ := twoEntries_sums
  have eb : bestConstant twoEntries = 11 * log (11 / (101 / 5)) - 11 := by rw [← e1, ← e2]; rfl
  have k : log (11 / (101 / 5) : ℝ) ≤ 11 / (101 / 5) - 1 := log_le_sub_one_of_pos (by norm_num)
  have S : ∀ z, log (1 - logistic.F z) = -log (1 + exp z) := fun z => by
    have : 1 - logistic.F z = (1 + exp z)⁻¹ := by
      simp only [logistic]; rw [exp_neg]; have := exp_pos z; field_simp; ring
    rw [this, log_inv]
  have hz : ∀ z, log (haz logistic z) = z - log (1 + exp z) := fun z => by
    have : haz logistic z = exp z / (1 + exp z) := by rw [haz_logistic, exp_neg]; have := exp_pos z; field_simp; ring
    rw [this, log_div (exp_pos _).ne' (by positivity), log_exp]
  have row : ∀ (n l p : ℝ), logistic.add 2 (-10) ⟨.at p, (l : EReal), ⊤, n⟩ = n * (log 2 + (2 * p - 10) - 2 * log (1 + exp (2 * p - 10)) + log (1 + exp (2 * l - 10))) := fun n l p => by
    have w : logistic.chance 2 (-10) l ⊤ = 1 - logistic.F (2 * l - 10) := by simp [Law.chance, sub_eq_add_neg]
    have s0 : 0 < 1 - logistic.F (2 * p - 10) := sub_pos.mpr (logistic.F_lt_one _)
    have s1 : logistic.dens 2 (-10) p = 2 * (haz logistic (2 * p - 10) * (1 - logistic.F (2 * p - 10))) := by
      simp only [Law.dens, haz, ← sub_eq_add_neg]; field_simp
    simp only [Law.add, Law.seen]
    rw [w, s1, log_mul two_ne_zero (mul_pos (haz_pos _) s0).ne', log_mul (haz_pos _).ne' s0.ne', hz, S, S]; ring
  rw [eb, Law.lik, Fin.sum_univ_two]
  have r0 : logistic.add 2 (-10) (twoEntries 0) = _ := row 1 0 (1 / 5)
  have r1 : logistic.add 2 (-10) (twoEntries 1) = _ := row 10 3 5
  rw [r0, r1]
  norm_num
  -- what is left is small
  have b1 : log (1 + exp (-48 / 5)) ≤ exp (-48 / 5) := by have := log_le_sub_one_of_pos (show 0 < 1 + exp (-48 / 5 : ℝ) by positivity); linarith
  have b2 : exp (-48 / 5 : ℝ) ≤ 1 / 100 := by
    have : exp (-48 / 5 : ℝ) = (exp (48 / 5))⁻¹ := by rw [← exp_neg]; norm_num
    rw [this, inv_le_comm₀ (exp_pos _) (by norm_num)]
    have h := quadratic_le_exp_of_nonneg (show (0 : ℝ) ≤ 24 / 5 by norm_num)
    have h2 : exp (48 / 5 : ℝ) = exp (24 / 5) * exp (24 / 5) := by rw [← exp_add]; norm_num
    rw [h2]; norm_num at h ⊢; nlinarith
  have b3 : 0 ≤ log (1 + exp (-10 : ℝ)) := log_nonneg (by linarith [exp_pos (-10 : ℝ)])
  have b4 : 0 ≤ log (1 + exp (-4 : ℝ)) := log_nonneg (by linarith [exp_pos (-4 : ℝ)])
  have b5 := log_two_lt_d9
  norm_num at k
  linarith

/-- The member `a = 1.6`, `b = -1.6` is above the best constant hazard: about -22.24 against -22.66. -/
lemma oneEntry_member : bestConstant oneEntry ≤ largest.lik oneEntry (8 / 5) (-(8 / 5)) := by
  obtain ⟨e1, e2⟩ := oneEntry_sums
  have eb : bestConstant oneEntry = 15 * log (15 / 25) - 15 := by rw [← e1, ← e2]; rfl
  have S : ∀ z, 1 - largest.F z = 1 - exp (-exp (-z)) := fun z => rfl
  have sp : ∀ z, 0 < 1 - largest.F z := fun z => sub_pos.mpr (largest.F_lt_one z)
  -- the chance to live past the entry is below 1
  have b0 : log (1 - largest.F (-(8 / 5))) ≤ 0 := log_nonpos (sp _).le (by linarith [largest.F_pos (-(8 / 5))])
  have r0 : largest.add (8 / 5) (-(8 / 5)) (oneEntry 0) = 15 * (log (8 / 5) - 1 - log (1 - largest.F (-(8 / 5)))) := by
    have w : largest.chance (8 / 5) (-(8 / 5)) (0 : ℝ) ⊤ = 1 - largest.F (-(8 / 5)) := by simp only [Law.chance, Law.upTo_top, Law.upTo_coe]; norm_num
    have s1 : largest.dens (8 / 5) (-(8 / 5)) 1 = 8 / 5 * exp (-1) := by simp only [Law.dens, largest]; norm_num
    have : oneEntry 0 = ⟨.at (1 : ℝ), (0 : ℝ), ⊤, 15⟩ := rfl
    rw [this]; simp only [Law.add, Law.seen]
    rw [w, s1, log_mul (by norm_num) (exp_pos _).ne', log_exp]; ring
  have r1 : largest.add (8 / 5) (-(8 / 5)) (oneEntry 1) = log (1 - largest.F (72 / 5)) - log (1 - largest.F (-(8 / 5))) := by
    have w : largest.chance (8 / 5) (-(8 / 5)) (0 : ℝ) ⊤ = 1 - largest.F (-(8 / 5)) := by simp only [Law.chance, Law.upTo_top, Law.upTo_coe]; norm_num
    have s1 : largest.chance (8 / 5) (-(8 / 5)) (10 : ℝ) ⊤ = 1 - largest.F (72 / 5) := by simp only [Law.chance, Law.upTo_top, Law.upTo_coe]; norm_num
    have : oneEntry 1 = ⟨.within (10 : ℝ) ⊤, (0 : ℝ), ⊤, 1⟩ := rfl
    rw [this]; simp only [Law.add, Law.seen]
    rw [w, s1, one_mul]
  -- `1 - e^(-v) ≥ v / (1 + v)`
  have b1 : -(72 / 5) - exp (-(72 / 5)) ≤ log (1 - largest.F (72 / 5)) := by
    set v := exp (-(72 / 5 : ℝ)) with hv
    have v0 : 0 < v := exp_pos _
    have h1 := add_one_le_exp v
    have h2 : v / (1 + v) ≤ 1 - exp (-v) := by
      rw [exp_neg, div_le_iff₀ (by linarith)]
      have : (exp v)⁻¹ * (1 + v) ≤ 1 := by rw [inv_mul_le_iff₀ (exp_pos _)]; linarith
      nlinarith
    have h3 := log_le_log (by positivity) h2
    have h4 := log_le_sub_one_of_pos (show 0 < 1 + v by linarith)
    rw [log_div v0.ne' (by linarith), hv, log_exp, ← hv] at h3
    rw [S, ← hv]; linarith
  have b2 : exp (-(72 / 5 : ℝ)) ≤ 1 / 100 := by
    rw [exp_neg, inv_le_comm₀ (exp_pos _) (by norm_num)]
    have h := quadratic_le_exp_of_nonneg (show (0 : ℝ) ≤ 36 / 5 by norm_num)
    have h2 : exp (72 / 5 : ℝ) = exp (36 / 5) * exp (36 / 5) := by rw [← exp_add]; norm_num
    rw [h2]; norm_num at h ⊢; nlinarith
  -- `log (8 / 3) > 0.97`
  have b3 : 97 / 100 ≤ log (8 / 3 : ℝ) := by
    rw [le_log_iff_exp_le (by norm_num)]
    exact (exp_between (x := 97 / 100) (lo := 0) (hi := 8 / 3) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial]) (by norm_num [Finset.sum_range_succ, Nat.factorial])).2
  have b4 : log (8 / 3 : ℝ) = log (8 / 5) - log (15 / 25) := by rw [← log_div (by norm_num) (by norm_num)]; norm_num
  rw [eb, Law.lik, Fin.sum_univ_two, r0, r1]
  linarith

/-- **Theorem 7b** of truncated.rst. Where the units entered at different ages `D > 0` is not needed for the Logistic, and so for the LogLogistic on the logs, with failures only. -/
theorem logistic_beyond : (∀ i, ∃ y, (twoEntries i).seen = .at y) ∧ Late twoEntries ∧ tilt twoEntries (rate twoEntries) < 0 ∧ Family.logistic.law.HasBest twoEntries := by
  refine ⟨fun i => ?_, twoEntries_late, twoEntries_tilt, (late_reaches_iff .logistic twoEntries_late ⟨0, 1 / 5, by simp [twoEntries]⟩).mpr ⟨twoEntries_apart, 2, -10, two_pos, twoEntries_member⟩⟩
  fin_cases i
  · exact ⟨1 / 5, by simp [twoEntries]⟩
  · exact ⟨5, by simp [twoEntries]⟩

/-- **Theorem 7b**, for the GumbelLEV: not even where all entered at one age. -/
theorem largest_beyond : (∀ i, (oneEntry i).l = (0 : ℝ)) ∧ Late oneEntry ∧ tilt oneEntry (rate oneEntry) < 0 ∧ Family.largest.law.HasBest oneEntry := by
  refine ⟨fun i => ?_, oneEntry_late, oneEntry_tilt, (late_reaches_iff .largest oneEntry_late ⟨0, 1, by simp [oneEntry]⟩).mpr ⟨oneEntry_apart, 8 / 5, -(8 / 5), by norm_num, oneEntry_member⟩⟩
  fin_cases i <;> simp [oneEntry]

end Surpyval.TruncatedBestBeyond

#print axioms Surpyval.TruncatedBestBeyond.logistic_beyond
#print axioms Surpyval.TruncatedBestBeyond.largest_beyond
