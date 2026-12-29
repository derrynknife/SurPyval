import SurpyvalProofs.RepairAriItems

/-!
# Imperfect repair: ARI can have two peaks (`docs/proofs/repair.rst`, "Peaks", after Theorem 12)

One item that failed at 1, 2, 4, 8 and 16 and still runs at 32, a power law, memory 1. On the line `b = 1` no likelihood is above `4 log (4 / 31) - 5`,
and on each side of it there is one that is.
-/

open Finset Real Filter Topology MeasureTheory

namespace Surpyval.RepairAriPeaks

open RepairAges RepairRows RepairAri RepairAriBest RepairAriItems

section Any

variable {ι : Type*} [Fintype ι] {p : ℕ} {S : RepairAri.Rows ι p}

/-- "By the proof of Theorem 12 the likelihood has a highest point on `0 < b ≤ 1` ... -/
lemma best_small (h : S.Legal) (hs : ¬S.Separates) : S.HasBest .power (Set.Ioc 0 1) := by
  have hN : (0 : ℝ) < RepairAriBest.fails S := by exact_mod_cast RepairAriBest.fails_pos h
  set M := S.logLik .power 1 1 0
  obtain ⟨D, hD⟩ := power_small h
  set b₀ := min 1 (exp ((M - D) / RepairAriBest.fails S))
  have hb₀ : 0 < b₀ := lt_min one_pos (exp_pos _)
  refine ari_exists h hs (K := Set.Icc b₀ 1) (fun b hb => show (0 : ℝ) < b from hb.1) isCompact_Icc (fun b hb => ⟨hb₀.trans_le hb.1, hb.2⟩)
    (b₀ := 1) ⟨one_pos, le_rfl⟩ fun P hP hM => ⟨?_, hP.2.1.2⟩
  have hb : 0 < P.2.1 := hP.2.1.1
  refine (min_le_right _ _).trans ?_
  rw [← le_log_iff_exp_le hb, div_le_iff₀ hN]
  linarith [hD P.1 hP.1 P.2.1 hb hP.2.1.2 hP.2.2 P.2.2, mul_comm (log P.2.1) (RepairAriBest.fails S : ℝ)]

/-- ... and one on `b ≥ 1`." -/
lemma best_large (h : S.Legal) (hs : ¬S.Separates) (hl : ¬S.AllLast .power) : S.HasBest .power (Set.Ici 1) := by
  have hN : (0 : ℝ) < RepairAriBest.fails S := by exact_mod_cast RepairAriBest.fails_pos h
  obtain ⟨c, hc, C, hC⟩ := ari_large h hs hl
  set M := S.logLik .power 1 1 0
  set b₁ := max 2 ((RepairAriBest.fails S * (-log (c / (2 * RepairAriBest.fails S)) - 1) + C - M) / (c / 2))
  refine ari_exists h hs (K := Set.Icc 1 b₁) (fun b (hb : 1 ≤ b) => show (0 : ℝ) < b by linarith) isCompact_Icc (fun b hb => hb.1)
    (b₀ := 1) (Set.mem_Ici.2 le_rfl) fun P hP hM => ⟨hP.2.1, ?_⟩
  rcases le_total P.2.1 2 with h2 | h2
  · exact h2.trans (le_max_left _ _)
  · refine le_trans ?_ (le_max_right _ _)
    have hb : 0 < P.2.1 := by linarith
    rw [le_div_iff₀ (by positivity)]
    have h3 := RepairBest.sub_mul_exp_le (show 0 < c / (2 * RepairAriBest.fails S) by positivity) (log P.2.1)
    rw [exp_log hb] at h3
    have h4 := mul_le_mul_of_nonneg_left h3 hN.le
    have h5 : (RepairAriBest.fails S : ℝ) * (log P.2.1 - c / (2 * RepairAriBest.fails S) * P.2.1) =
        RepairAriBest.fails S * log P.2.1 - c / 2 * P.2.1 := by field_simp
    linarith [hC P.1 hP.1 P.2.1 h2 hP.2.2 P.2.2]

/-- A highest point over the shapes `Sh`, all of those near it, is a peak. -/
lemma peak_of_best {Sh : Set ℝ} {P : ℝ × ℝ × (ℝ × (Fin p → ℝ))} (hSh : Sh ∈ 𝓝 P.2.1)
    (hbest : ∀ P' ∈ S.Dom .power Sh, S.logLik .power P'.1 P'.2.1 P'.2.2 ≤ S.logLik .power P.1 P.2.1 P.2.2) :
    IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin p → ℝ)) => S.logLik .power P.1 P.2.1 P.2.2) (S.Dom .power Base.power.shapes) P := by
  have c : Tendsto (fun P : ℝ × ℝ × (ℝ × (Fin p → ℝ)) => P.2.1) (𝓝[S.Dom .power Base.power.shapes] P) (𝓝 P.2.1) :=
    ((by fun_prop : Continuous fun P : ℝ × ℝ × (ℝ × (Fin p → ℝ)) => P.2.1).tendsto P).mono_left nhdsWithin_le_nhds
  filter_upwards [c.eventually hSh, self_mem_nhdsWithin] with X h1 h2
  exact hbest X ⟨h2.1, h1, h2.2.2⟩

end Any

/-- One item that failed at 1, 2, 4, 8 and 16 and still runs at 32. -/
def five : Unit → Item 0 := fun _ => ⟨[1, 1, 2, 4, 8, 16], true, ![]⟩

lemma five_legal (i : Unit) : (five i).Legal := by
  refine ⟨by simp [five], fun x hx => ?_, by simp [five], fun _ => by simp [five]⟩
  simp only [five, List.mem_cons, List.not_mem_nil, or_false] at hx
  rcases hx with rfl | rfl | rfl | rfl | rfl | rfl <;> norm_num

/-- Its rows, under ARI with memory 1. -/
noncomputable def S : RepairAri.Rows (Σ i, Fin (five i).gaps.length) 0 := ariRows (some 1) five

lemma S_legal : S.Legal := ariRows_legal five_legal ⟨(), Or.inr (by simp [five])⟩ fun θ h => by
  have := h ()
  simp only [Matrix.dotProduct_of_isEmpty, add_zero] at this
  exact Prod.ext this (Subsingleton.elim _ _)

/-- The `j`-th row. -/
def row (j : Fin 6) : Σ i, Fin (five i).gaps.length := ⟨(), j⟩

lemma sum_rows (f : (Σ i, Fin (five i).gaps.length) → ℝ) : ∑ r, f r = ∑ j : Fin 6, f (row j) := by
  rw [Fintype.sum_sigma, univ_unique, sum_singleton]; rfl

lemma S_lo (j : Fin 6) : S.lo (row j) = ![0, 1, 2, 4, 8, 16] j := by
  show startAge (five ()).gaps j = _
  fin_cases j <;> simp [startAge, five] <;> norm_num

lemma S_hi (j : Fin 6) : S.hi (row j) = ![1, 2, 4, 8, 16, 32] j := by
  show startAge (five ()).gaps (j + 1) = _
  fin_cases j <;> simp [startAge, five] <;> norm_num

lemma S_fail (j : Fin 6) : S.fail (row j) = ![true, true, true, true, true, false] j := by fin_cases j <;> rfl

lemma S_hist (j : Fin 6) : S.hist (row j) = ![[], [1], [2], [4], [8], [16]] j := by
  show (List.range (reach (some 1) j)).map (fun k => startAge (five ()).gaps (j - k)) = _
  fin_cases j <;> simp [startAge, five, reach] <;> norm_num

lemma S_eta (θ : ℝ × (Fin 0 → ℝ)) (r) : S.eta θ r = θ.1 := by simp [RepairAri.Rows.eta]

lemma S_not_separates : ¬S.Separates := by
  rintro ⟨θ, h0, -, r, hr⟩
  have := h0 (row 0) (by rw [S_fail]; rfl)
  rw [S_eta] at this hr
  exact absurd this hr.ne

lemma S_not_last : ¬S.AllLast .power := by
  rintro ⟨h1, θ, h2, h3⟩
  have hf : S.fail (row 0) = true := by rw [S_fail]; rfl
  have h4 := h2 _ hf
  have h5 := h3 (row 5)
  rw [← h1 _ hf, S_hi, S_eta] at h4
  rw [S_eta, ← h4] at h5
  have h6 := S_legal.last_hi (row 5)
  rw [S_hi] at h6
  have h7 : log (S.hi (S.last (row 5))) ≤ log 1 := h5
  have h8 : (32 : ℝ) ≤ S.hi (S.last (row 5)) := h6
  have := (log_le_log_iff (by linarith) one_pos).1 h7
  linarith

/-- `L` of these rows. -/
lemma S_logLik (s b : ℝ) (θ : ℝ × (Fin 0 → ℝ)) : S.logLik .power s b θ =
    5 * θ.1 + ∑ j : Fin 5, log (inten (Base.power.φ b) s (S.hist (row j.castSucc)) (S.hi (row j.castSucc))) -
      exp θ.1 * ∑ j, S.risk .power (row j) s b := by
  rw [RepairAri.Rows.logLik, sum_rows, sum_rows, mul_sum]
  congr 1
  · rw [Fin.sum_univ_castSucc]
    have : ∀ j : Fin 5, S.fail (row j.castSucc) = true := fun j => by rw [S_fail]; fin_cases j <;> rfl
    have h5 : ¬S.fail (row (Fin.last 5)) = true := by rw [S_fail]; simp [Fin.last]
    simp only [this, ite_true, ite_eq_right h5, S_eta, add_zero, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    norm_num
  · exact sum_congr rfl fun j _ => by rw [S_eta]

lemma inten_one_back (φ : ℝ → ℝ) (s T t : ℝ) : inten φ s [T] t = φ t - (1 - s) * φ T := by simp [inten]

/-- On the line `b = 1` the likelihood is at most `4 log (4 / 31) - 5`. -/
theorem line_low {s : ℝ} (hs : s ∈ Set.Icc (0 : ℝ) 1) (hd : ∀ r, S.fail r = true → 0 < inten (Base.power.φ 1) s (S.hist r) (S.hi r))
    (θ : ℝ × (Fin 0 → ℝ)) : S.logLik .power s 1 θ ≤ 4 * log (4 / 31) - 5 := by
  have hφ : ∀ t, Base.power.φ 1 t = 1 := fun t => by simp [Base.φ]
  have i0 : ∀ t, inten (Base.power.φ 1) s [] t = 1 := fun t => by rw [inten_nil, hφ]
  have i1 : ∀ T t, inten (Base.power.φ 1) s [T] t = s := fun T t => by rw [inten_one_back, hφ, hφ]; ring
  have hs0 : 0 < s := by
    have := hd (row 1) (by rw [S_fail]; rfl)
    rw [S_hist] at this
    exact (i1 _ _) ▸ this
  have r0 : S.risk .power (row 0) s 1 = 1 := by
    rw [RepairAri.Rows.risk, S_hist, S_lo, S_hi]
    show ∫ t in (0 : ℝ)..1, max (inten _ s [] t) 0 = 1
    simp [i0]
  have r1 : ∀ j : Fin 5, S.risk .power (row j.succ) s 1 = s * ![1, 2, 4, 8, 16] j := fun j => by
    have hh : ∃ T, S.hist (row j.succ) = [T] := by rw [S_hist]; fin_cases j <;> exact ⟨_, rfl⟩
    obtain ⟨T, hT⟩ := hh
    rw [RepairAri.Rows.risk, hT, S_lo, S_hi]
    simp only [i1, max_eq_left hs0.le, intervalIntegral.integral_const, smul_eq_mul]
    fin_cases j <;> simp <;> ring
  have logs : ∑ j : Fin 5, log (inten (Base.power.φ 1) s (S.hist (row j.castSucc)) (S.hi (row j.castSucc))) = 4 * log s := by
    simp only [Fin.sum_univ_five, S_hist]
    show log (inten _ s [] _) + log (inten _ s [_] _) + log (inten _ s [_] _) + log (inten _ s [_] _) + log (inten _ s [_] _) = _
    simp only [i0, i1, log_one]; ring
  have risks : ∑ j, S.risk .power (row j) s 1 = 1 + 31 * s := by
    rw [Fin.sum_univ_succ, r0]
    simp only [r1, Fin.sum_univ_five]
    simp; ring
  rw [S_logLik, logs, risks]
  set y := 31 * s
  have hy : 0 < y := by positivity
  -- the best scale
  have h1 := RepairBest.sub_mul_exp_le (show 0 < (1 + y) / 5 by positivity) θ.1
  rw [log_div (by positivity) (by norm_num)] at h1
  -- `4 log (y / 4) ≤ 5 log ((1 + y) / 5)`
  have h2 := log_le_sub_one_of_pos (show 0 < y / 4 * (5 / (1 + y)) by positivity)
  have h3 := log_le_sub_one_of_pos (show 0 < 5 / (1 + y) by positivity)
  have h4 : 4 * (y / 4 * (5 / (1 + y)) - 1) + (5 / (1 + y) - 1) = 0 := by field_simp; ring
  rw [log_mul (by positivity) (by positivity), log_div (by positivity) (by positivity)] at h2
  rw [log_div (by positivity) (by positivity)] at h3 h2
  have h5 : log s = log y - log 31 := by simp only [y]; rw [log_mul (by norm_num) hs0.ne']; ring
  rw [log_div (by norm_num) (by norm_num), h5]
  linarith

/-- At `s = 1`, `b = 1 / 2` there is a likelihood above it. -/
theorem small_high : 4 * log (4 / 31) - 5 < S.logLik .power 1 (1 / 2) (log (11 / 25), 0) := by
  have r : ∀ j, S.risk .power (row j) 1 (1 / 2) = 2 * √(S.hi (row j)) - 2 * √(S.lo (row j)) := fun j => by
    have e : S.risk .power (row j) 1 (1 / 2) = ∫ t in S.lo (row j)..S.hi (row j), Base.power.φ (1 / 2) t := by
      refine intervalIntegral.integral_congr fun t ht => ?_
      rw [Set.uIcc_of_le (S_legal.lo_le _)] at ht
      show max (inten _ _ _ _) 0 = _
      rw [inten_one]
      exact max_eq_left (Base.power.φ_nonneg _ ((S_legal.lo_nonneg _).trans ht.1))
    rw [e, φ_integral (B := .power) (show (0 : ℝ) < 1 / 2 by norm_num) (by norm_num), sqrt_eq_rpow, sqrt_eq_rpow]
    show (_ - _) / _ = _
    ring
  have risks : ∑ j, S.risk .power (row j) 1 (1 / 2) = 2 * √32 := by
    simp only [r, Fin.sum_univ_six, S_hi, S_lo]
    simp
  have hφ : ∀ t : ℝ, 0 < t → log (Base.power.φ (1 / 2) t) = -(1 / 2) * log t := fun t ht => by
    rw [show Base.power.φ (1 / 2) t = t ^ ((1 : ℝ) / 2 - 1) from rfl, log_rpow ht]; norm_num
  have p2 : ∀ n : ℕ, log ((2 : ℝ) ^ n) = n * log 2 := fun n => Real.log_pow 2 n
  have logs : ∑ j : Fin 5, log (inten (Base.power.φ (1 / 2)) 1 (S.hist (row j.castSucc)) (S.hi (row j.castSucc))) = -(5 * log 2) := by
    simp only [inten_one, Fin.sum_univ_five, S_hi]
    show log (Base.power.φ (1 / 2) 1) + log (Base.power.φ (1 / 2) 2) + log (Base.power.φ (1 / 2) 4) + log (Base.power.φ (1 / 2) 8) +
      log (Base.power.φ (1 / 2) 16) = _
    rw [hφ 1 one_pos, hφ 2 (by norm_num), hφ 4 (by norm_num), hφ 8 (by norm_num), hφ 16 (by norm_num), log_one,
      show (4 : ℝ) = 2 ^ 2 by norm_num, show (8 : ℝ) = 2 ^ 3 by norm_num, show (16 : ℝ) = 2 ^ 4 by norm_num, p2, p2, p2]
    push_cast; ring
  rw [S_logLik, logs, risks]
  show _ < 5 * log (11 / 25) + _ - exp (log (11 / 25)) * _
  rw [exp_log (by norm_num)]
  have h32 : √32 ≤ 5.66 := by rw [sqrt_le_left (by norm_num)]; norm_num
  have key : 0 < 5 * log (11 / 25) - 5 * log 2 - 4 * log (4 / 31) := by
    have : 5 * log (11 / 25) - 5 * log 2 - 4 * log (4 / 31) = log ((11 / 25) ^ 5 / 2 ^ 5 / (4 / 31) ^ 4) := by
      rw [log_div (x := (11 / 25 : ℝ) ^ 5 / 2 ^ 5) (by norm_num) (by norm_num), log_div (x := (11 / 25 : ℝ) ^ 5) (by norm_num) (by norm_num),
        Real.log_pow, Real.log_pow, Real.log_pow]; push_cast; ring
    rw [this]; exact log_pos (by norm_num)
  linarith

lemma pow_power (n : ℕ) (x : ℝ) : ((2 : ℝ) ^ n) ^ x = ((2 : ℝ) ^ x) ^ n := by
  rw [← rpow_natCast, ← rpow_natCast, ← rpow_mul (by norm_num), ← rpow_mul (by norm_num), mul_comm]

/-- At `s = 0`, `b = 1.1` there is a likelihood above it. -/
theorem large_high : (∀ r, S.fail r = true → 0 < inten (Base.power.φ (11 / 10)) 0 (S.hist r) (S.hi r)) ∧
    4 * log (4 / 31) - 5 < S.logLik .power 0 (11 / 10) (log (100 / 49), 0) := by
  set a : ℝ := (2 : ℝ) ^ ((1 : ℝ) / 10)
  have ha0 : 0 < a := by positivity
  have ha10 : a ^ 10 = 2 := by rw [← rpow_natCast, ← rpow_mul (by norm_num)]; norm_num
  have ha1 : 1.0717 < a := by
    by_contra h
    have := pow_le_pow_left₀ ha0.le (not_lt.1 h) 10
    rw [ha10] at this; norm_num at this
  have ha2 : a < 1.0718 := by
    by_contra h
    have := pow_le_pow_left₀ (by norm_num) (not_lt.1 h) 10
    rw [ha10] at this; norm_num at this
  -- the baseline at the powers of 2
  have hφ : ∀ n : ℕ, Base.power.φ (11 / 10) (2 ^ n) = a ^ n := fun n => by
    show ((2 : ℝ) ^ n) ^ ((11 : ℝ) / 10 - 1) = _
    rw [show (11 : ℝ) / 10 - 1 = 1 / 10 by norm_num, pow_power]
  have h11 : (2 : ℝ) ^ ((11 : ℝ) / 10) = 2 * a := by
    rw [show (11 : ℝ) / 10 = 1 + 1 / 10 by norm_num, rpow_add (by norm_num), rpow_one]
  have hib : ∀ n : ℕ, inten (Base.power.φ (11 / 10)) 0 [2 ^ n] (2 ^ (n + 1)) = a ^ n * (a - 1) := fun n => by
    rw [inten_one_back, hφ, hφ]; ring
  have hib0 : ∀ n : ℕ, a - 1 ≤ a ^ n * (a - 1) := fun n => le_mul_of_one_le_left (by linarith) (one_le_pow₀ (by linarith))
  have rs : ∀ (j : Fin 6) (n : ℕ), S.lo (row j) = 2 ^ n → S.hi (row j) = 2 ^ (n + 1) → S.hist (row j) = [2 ^ n] →
      S.risk .power (row j) 0 (11 / 10) = (2 * a) ^ n * (2 * a - 21 / 10) / (11 / 10) := fun j n h1 h2 h3 => by
    have hp : (0 : ℝ) < 2 ^ n := by positivity
    have hle : (2 : ℝ) ^ n ≤ 2 ^ (n + 1) := pow_le_pow_right₀ (by norm_num) (Nat.le_succ n)
    have e : S.risk .power (row j) 0 (11 / 10) = ∫ t in (2 : ℝ) ^ n..2 ^ (n + 1), (Base.power.φ (11 / 10) t - Base.power.φ (11 / 10) (2 ^ n)) := by
      rw [RepairAri.Rows.risk, h1, h2, h3]
      refine intervalIntegral.integral_congr fun t ht => ?_
      rw [Set.uIcc_of_le hle] at ht
      show max (inten _ _ _ _) 0 = _
      rw [inten_one_back, sub_zero, one_mul]
      refine max_eq_left (sub_nonneg.2 ?_)
      exact rpow_le_rpow hp.le ht.1 (by norm_num)
    have hi := S_legal.φ_there (B := .power) (row j) (b := 11 / 10) (show (0 : ℝ) < 11 / 10 by norm_num)
    rw [h1, h2] at hi
    rw [e, intervalIntegral.integral_sub hi intervalIntegrable_const, intervalIntegral.integral_const, smul_eq_mul, hφ,
      φ_integral (B := .power) (show (0 : ℝ) < 11 / 10 by norm_num) (by norm_num)]
    show (((2 : ℝ) ^ (n + 1)) ^ ((11 : ℝ) / 10) - ((2 : ℝ) ^ n) ^ ((11 : ℝ) / 10)) / (11 / 10) - (2 ^ (n + 1) - 2 ^ n) * a ^ n = _
    rw [pow_power, pow_power, h11, mul_pow, mul_pow]; ring
  have r0 : S.risk .power (row 0) 0 (11 / 10) = 1 / (11 / 10) := by
    have e := S_legal.risk_first (B := .power) (row 0) 0 (11 / 10)
    rw [show S.first (row 0) = row 0 from rfl, S_hi, φ_integral (B := .power) (show (0 : ℝ) < 11 / 10 by norm_num) (by norm_num)] at e
    rw [e]
    show ((1 : ℝ) ^ ((11 : ℝ) / 10) - 0 ^ ((11 : ℝ) / 10)) / (11 / 10) = _
    rw [one_rpow, zero_rpow (by norm_num), sub_zero]
  have r1 := rs 1 0 (by rw [S_lo]; norm_num) (by rw [S_hi]; norm_num) (by rw [S_hist]; norm_num)
  have r2 := rs 2 1 (by rw [S_lo]; norm_num) (by rw [S_hi]; norm_num) (by rw [S_hist]; norm_num)
  have r3 := rs 3 2 (by rw [S_lo]; norm_num) (by rw [S_hi]; norm_num) (by rw [S_hist]; norm_num)
  have r4 := rs 4 3 (by rw [S_lo]; norm_num) (by rw [S_hi]; norm_num) (by rw [S_hist]; norm_num)
  have r5 := rs 5 4 (by rw [S_lo]; norm_num) (by rw [S_hi]; norm_num) (by rw [S_hist]; norm_num)
  have risks : ∑ j, S.risk .power (row j) 0 (11 / 10) ≤ 2.45 := by
    rw [Fin.sum_univ_six, r0, r1, r2, r3, r4, r5]
    set y := 2 * a
    have y0 : 0 < y := by positivity
    have y2 : y ≤ 2.1436 := by simp only [y]; linarith
    have p2 : y ^ 2 ≤ 2.1436 ^ 2 := by gcongr
    have p3 : y ^ 3 ≤ 2.1436 ^ 3 := by gcongr
    have p4 : y ^ 4 ≤ 2.1436 ^ 4 := by gcongr
    have y1 : 0 ≤ y - 21 / 10 := by simp only [y]; linarith
    have s1 : 1 + y + y ^ 2 + y ^ 3 + y ^ 4 ≤ 38.72 := by norm_num at p2 p3 p4 ⊢; linarith
    have s2 : (1 + y + y ^ 2 + y ^ 3 + y ^ 4) * (y - 21 / 10) ≤ 38.72 * 0.0436 := by
      have : y - 21 / 10 ≤ 0.0436 := by linarith
      gcongr
    norm_num at s2 ⊢
    linarith
  have ib : ∀ (j : Fin 6) (n : ℕ), S.hi (row j) = 2 ^ (n + 1) → S.hist (row j) = [2 ^ n] →
      a - 1 ≤ inten (Base.power.φ (11 / 10)) 0 (S.hist (row j)) (S.hi (row j)) := fun j n h1 h2 => by
    rw [h1, h2, hib]; exact hib0 n
  have i1 := ib 1 0 (by rw [S_hi]; norm_num) (by rw [S_hist]; norm_num)
  have i2 := ib 2 1 (by rw [S_hi]; norm_num) (by rw [S_hist]; norm_num)
  have i3 := ib 3 2 (by rw [S_hi]; norm_num) (by rw [S_hist]; norm_num)
  have i4 := ib 4 3 (by rw [S_hi]; norm_num) (by rw [S_hist]; norm_num)
  have i0 : inten (Base.power.φ (11 / 10)) 0 (S.hist (row 0)) (S.hi (row 0)) = 1 := by
    rw [S_hist, S_hi]
    show inten _ 0 [] 1 = 1
    rw [inten_nil]
    show (1 : ℝ) ^ _ = 1
    rw [one_rpow]
  have ha : 0 < a - 1 := by linarith
  constructor
  · rintro ⟨⟨⟩, j⟩ hf
    change Fin 6 at j
    have hf' : S.fail (row j) = true := hf
    show 0 < inten _ 0 (S.hist (row j)) (S.hi (row j))
    fin_cases j
    · exact i0 ▸ one_pos
    · exact ha.trans_le i1
    · exact ha.trans_le i2
    · exact ha.trans_le i3
    · exact ha.trans_le i4
    · rw [S_fail] at hf'; exact absurd hf' (by simp)
  · rw [S_logLik, Fin.sum_univ_five]
    show _ < 5 * log (100 / 49) + (log (inten _ 0 (S.hist (row 0)) (S.hi (row 0))) + log (inten _ 0 (S.hist (row 1)) (S.hi (row 1))) +
      log (inten _ 0 (S.hist (row 2)) (S.hi (row 2))) + log (inten _ 0 (S.hist (row 3)) (S.hi (row 3))) +
      log (inten _ 0 (S.hist (row 4)) (S.hi (row 4)))) - exp (log (100 / 49)) * _
    rw [i0, log_one, exp_log (by norm_num)]
    have l := log_lt_log (by norm_num) (show (0.0717 : ℝ) < a - 1 by linarith)
    have l1 := log_le_log ha i1
    have l2 := log_le_log ha i2
    have l3 := log_le_log ha i3
    have l4 := log_le_log ha i4
    have key : 0 < 5 * log (100 / 49) + 4 * log 0.0717 - 4 * log (4 / 31) := by
      have : 5 * log (100 / 49) + 4 * log 0.0717 - 4 * log (4 / 31) = log ((100 / 49) ^ 5 * 0.0717 ^ 4 / (4 / 31) ^ 4) := by
        rw [log_div (x := (100 / 49 : ℝ) ^ 5 * 0.0717 ^ 4) (by norm_num) (by norm_num), log_mul (by norm_num) (by norm_num),
          Real.log_pow, Real.log_pow, Real.log_pow]; push_cast; ring
      rw [this]; exact log_pos (by norm_num)
    linarith

attribute [local irreducible] S RepairAri.Rows.logLik

/-- **Theorem 12** of repair.rst, "Peaks": ARI can have more than one: one item that failed at 1, 2, 4, 8 and 16 and still runs at 32, under a power law
with memory 1, has a peak at a shape below 1 and one at a shape above 1; on the line between them no likelihood is as high as either. -/
theorem repair_ari_two_peaks : ∃ P ∈ S.Dom .power Base.power.shapes, ∃ P' ∈ S.Dom .power Base.power.shapes, P.2.1 < 1 ∧ 1 < P'.2.1 ∧
    IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => S.logLik .power P.1 P.2.1 P.2.2) (S.Dom .power Base.power.shapes) P ∧
    IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => S.logLik .power P.1 P.2.1 P.2.2) (S.Dom .power Base.power.shapes) P' ∧
    ∀ X ∈ S.Dom .power {1}, S.logLik .power X.1 X.2.1 X.2.2 < S.logLik .power P.1 P.2.1 P.2.2 ∧
      S.logLik .power X.1 X.2.1 X.2.2 < S.logLik .power P'.1 P'.2.1 P'.2.2 := by
  have low : ∀ X ∈ S.Dom .power {1}, S.logLik .power X.1 X.2.1 X.2.2 ≤ 4 * log (4 / 31) - 5 := by
    rintro ⟨s, b, θ⟩ ⟨h1, h2, h3⟩
    obtain rfl : b = 1 := h2
    exact line_low h1 h3 θ
  obtain ⟨P, hP, hbest⟩ := best_small S_legal S_not_separates
  obtain ⟨P', hP', hbest'⟩ := best_large S_legal S_not_separates S_not_last
  have d1 : ((1 : ℝ), (1 / 2 : ℝ), ((log (11 / 25), 0) : ℝ × (Fin 0 → ℝ))) ∈ S.Dom .power (Set.Ioc 0 1) :=
    one_mem_dom S_legal (by norm_num) _
  have d2 : ((0 : ℝ), (11 / 10 : ℝ), ((log (100 / 49), 0) : ℝ × (Fin 0 → ℝ))) ∈ S.Dom .power (Set.Ici 1) :=
    ⟨⟨le_rfl, zero_le_one⟩, Set.mem_Ici.2 (by norm_num), large_high.1⟩
  have b1 : S.logLik .power 1 (1 / 2) (log (11 / 25), 0) ≤ S.logLik .power P.1 P.2.1 P.2.2 := hbest _ d1
  have b2 : S.logLik .power 0 (11 / 10) (log (100 / 49), 0) ≤ S.logLik .power P'.1 P'.2.1 P'.2.2 := hbest' _ d2
  have h1 : 4 * log (4 / 31) - 5 < S.logLik .power P.1 P.2.1 P.2.2 := lt_of_lt_of_le small_high b1
  have h2 : 4 * log (4 / 31) - 5 < S.logLik .power P'.1 P'.2.1 P'.2.2 := lt_of_lt_of_le large_high.2 b2
  have n1 : P.2.1 ≠ 1 := fun e => absurd (low P ⟨hP.1, e, hP.2.2⟩) (not_le.2 h1)
  have n2 : P'.2.1 ≠ 1 := fun e => absurd (low P' ⟨hP'.1, e, hP'.2.2⟩) (not_le.2 h2)
  have l1 : P.2.1 < 1 := lt_of_le_of_ne hP.2.1.2 n1
  have l2 : 1 < P'.2.1 := lt_of_le_of_ne hP'.2.1 (Ne.symm n2)
  exact ⟨P, ⟨hP.1, hP.2.1.1, hP.2.2⟩, P', ⟨hP'.1, show (0 : ℝ) < _ by linarith, hP'.2.2⟩, l1, l2,
    peak_of_best (Ioc_mem_nhds hP.2.1.1 l1) hbest, peak_of_best (Ici_mem_nhds l2) hbest',
    fun X hX => ⟨(low X hX).trans_lt h1, (low X hX).trans_lt h2⟩⟩

#print axioms line_low
#print axioms repair_ari_two_peaks

end Surpyval.RepairAriPeaks
