import SurpyvalProofs.TruncatedRegressionsPins
import SurpyvalProofs.TruncatedRegressionsEnough

/-!
# As many peaks as one likes, for each of the three laws

Theorem 12 of `docs/proofs/truncated_regressions.rst`, and more than it says: for each law of the page, and for every `K`, there are regressions with a covariate, on units found failed and units still running, some of them seen through windows,
whose likelihood has `K` peaks at least. (The page says two for the smallest value's and the normal law, and no limit for the logistic. The data here are those of Theorem 8 of `docs/proofs/counting_peaks.rst`, with a second group of two units.)

In the first group (`x = (1, 0)`) of `4 N` units without a window `N` were found failed at 0 and `3 N` were running; and for each size `s i` three units are in the data only because they failed in `(-s i, s i)`, one found failed at 0 and two not.
In the second group (`x = (1, 1)`) one unit without a window was found failed at 0 and one was running.

`more_peaks`: there are `K` shapes `β j < β (j + 1)`, and between two that follow each other a parameter that no other of the closed strip is higher than, and that is higher than all at the two ends.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

variable {F g ψ : ℝ → ℝ} {K : ℕ}

/-- The rows. -/
noncomputable def peakRows (N : ℕ) (s : Fin K → ℝ) : Fin 4 ⊕ (Fin K × Bool) → LineRow
  | .inl 0 => ⟨.within ⊥ (0 : ℝ), ⊥, ⊤, N⟩
  | .inl 1 => ⟨.within (0 : ℝ) ⊤, ⊥, ⊤, (3 * N : ℕ)⟩
  | .inl 2 => ⟨.within ⊥ (0 : ℝ), ⊥, ⊤, (1 : ℕ)⟩
  | .inl 3 => ⟨.within (0 : ℝ) ⊤, ⊥, ⊤, (1 : ℕ)⟩
  | .inr (i, false) => ⟨.within (-s i : ℝ) (0 : ℝ), (-s i : ℝ), (s i : ℝ), (1 : ℕ)⟩
  | .inr (i, true) => ⟨.within (0 : ℝ) (s i : ℝ), (-s i : ℝ), (s i : ℝ), (2 : ℕ)⟩

/-- The covariates: 1, and whether the unit is of the second group. -/
def peakX : Fin 4 ⊕ (Fin K × Bool) → Fin 2 → ℝ
  | .inl 2 => ![1, 1]
  | .inl 3 => ![1, 1]
  | _ => ![1, 0]

lemma peakRows_legal {N : ℕ} (hN : 0 < N) {s : Fin K → ℝ} (hs : ∀ i, 0 < s i) : (∀ i, (peakRows N s i).Legal) ∧ (∀ i, ∃ n : ℕ, (peakRows N s i).n = n) ∧ ∀ i, ¬Exact (peakRows N s i) := by
  have w : ∀ n : ℕ, 0 < n → (0 : ℝ) < n := fun n hn => Nat.cast_pos.2 hn
  refine ⟨fun i => ?_, fun i => ?_, fun i => ?_⟩
  · match i with
    | .inl 0 => exact ⟨w _ hN, le_rfl, EReal.bot_lt_coe _, le_top⟩
    | .inl 1 => exact ⟨w _ (by omega), bot_le, EReal.coe_lt_top _, le_rfl⟩
    | .inl 2 => exact ⟨w _ one_pos, le_rfl, EReal.bot_lt_coe _, le_top⟩
    | .inl 3 => exact ⟨w _ one_pos, bot_le, EReal.coe_lt_top _, le_rfl⟩
    | .inr (i, false) => exact ⟨w _ one_pos, le_rfl, EReal.coe_lt_coe_iff.2 (by linarith [hs i]), EReal.coe_le_coe_iff.2 (hs i).le⟩
    | .inr (i, true) => exact ⟨w _ two_pos, EReal.coe_le_coe_iff.2 (by linarith [hs i]), EReal.coe_lt_coe_iff.2 (hs i), le_rfl⟩
  · match i with
    | .inl 0 => exact ⟨_, rfl⟩
    | .inl 1 => exact ⟨_, rfl⟩
    | .inl 2 => exact ⟨_, rfl⟩
    | .inl 3 => exact ⟨_, rfl⟩
    | .inr (i, false) => exact ⟨_, rfl⟩
    | .inr (i, true) => exact ⟨_, rfl⟩
  · match i with
    | .inl 0 => rintro ⟨y, h⟩; cases h
    | .inl 1 => rintro ⟨y, h⟩; cases h
    | .inl 2 => rintro ⟨y, h⟩; cases h
    | .inl 3 => rintro ⟨y, h⟩; cases h
    | .inr (i, false) => rintro ⟨y, h⟩; cases h
    | .inr (i, true) => rintro ⟨y, h⟩; cases h

lemma peakX_rank : LawFullRank (peakX (K := K)) := fun κ h => by
  have h0 := h (.inl 0)
  have h2 := h (.inl 2)
  simp only [peakX, dotProduct, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, one_mul, zero_mul, add_zero] at h0 h2
  funext j; fin_cases j
  · exact h0
  · show κ 1 = 0; linarith

/-- The likelihood: the units looked at once, those in windows, and the second group, whose number is its own. -/
lemma peakRows_lik (F g : ℝ → ℝ) (N : ℕ) (s : Fin K → ℝ) (θ : (Fin 2 → ℝ) × ℝ) :
    lawLik F g (peakRows N s) peakX θ = N * lookTerm F (θ.1 0) + windowSum F s (θ.1 0) θ.2 + (log (F (θ.1 0 + θ.1 1)) + log (1 - F (θ.1 0 + θ.1 1))) := by
  have x0 : (![1, 0] : Fin 2 → ℝ) ⬝ᵥ θ.1 = θ.1 0 := by simp [dotProduct, Fin.sum_univ_two]
  have x1 : (![1, 1] : Fin 2 → ℝ) ⬝ᵥ θ.1 = θ.1 0 + θ.1 1 := by simp [dotProduct, Fin.sum_univ_two]
  have look1 : ∀ (n μ b : ℝ), rowTerm F g ⟨.within ⊥ (0 : ℝ), ⊥, ⊤, n⟩ μ b = log (F μ) := fun n μ b => by
    show log (F (μ + b * 0) - 0) - log (1 - 0) = _
    rw [mul_zero, add_zero, sub_zero, sub_zero, log_one, sub_zero]
  have look2 : ∀ (n μ b : ℝ), rowTerm F g ⟨.within (0 : ℝ) ⊤, ⊥, ⊤, n⟩ μ b = log (1 - F μ) := fun n μ b => by
    show log (1 - F (μ + b * 0)) - log (1 - 0) = _
    rw [mul_zero, add_zero, sub_zero, log_one, sub_zero]
  have win1 : ∀ (n μ b t : ℝ), rowTerm F g ⟨.within (-t : ℝ) (0 : ℝ), (-t : ℝ), (t : ℝ), n⟩ μ b = log (F μ - F (μ - b * t)) - log (F (μ + b * t) - F (μ - b * t)) := fun n μ b t => by
    have : μ + b * -t = μ - b * t := by ring
    show log (F (μ + b * 0) - F (μ + b * -t)) - log (F (μ + b * t) - F (μ + b * -t)) = _
    rw [this, mul_zero, add_zero]
  have win2 : ∀ (n μ b t : ℝ), rowTerm F g ⟨.within (0 : ℝ) (t : ℝ), (-t : ℝ), (t : ℝ), n⟩ μ b = log (F (μ + b * t) - F μ) - log (F (μ + b * t) - F (μ - b * t)) := fun n μ b t => by
    have : μ + b * -t = μ - b * t := by ring
    show log (F (μ + b * t) - F (μ + b * 0)) - log (F (μ + b * t) - F (μ + b * -t)) = _
    rw [this, mul_zero, add_zero]
  unfold lawLik
  rw [Fintype.sum_sum_type, Fin.sum_univ_four, Fintype.sum_prod_type]
  have w : ∑ i : Fin K, ∑ j : Bool, (peakRows N s (.inr (i, j))).n * rowTerm F g (peakRows N s (.inr (i, j))) (peakX (K := K) (.inr (i, j)) ⬝ᵥ θ.1) θ.2 = windowSum F s (θ.1 0) θ.2 := by
    unfold windowSum windowTerm
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Fintype.sum_bool]
    simp only [peakRows, peakX, x0, win1, win2]
    push_cast; ring
  rw [w]
  simp only [peakRows, peakX, x0, x1, look1, look2, lookTerm]
  push_cast; ring

lemma windowSum_nonpos (h : LogConcaveLaw F g ψ) {s : Fin K → ℝ} (hs : ∀ i, 0 < s i) (x : ℝ) {b : ℝ} (hb : 0 < b) : windowSum F s x b ≤ 0 := Finset.sum_nonpos fun i _ => window_nonpos h x (mul_pos hb (hs i))

lemma windowSum_continuousAt (h : LogConcaveLaw F g ψ) {s : Fin K → ℝ} (hs : ∀ i, 0 < s i) {q : ℝ × ℝ} (hq : 0 < q.2) : ContinuousAt (fun q : ℝ × ℝ => windowSum F s q.1 q.2) q := by
  unfold windowSum
  refine tendsto_finsetSum _ fun i _ => ?_
  have c : ContinuousAt (fun q : ℝ × ℝ => (q.1, q.2 * s i)) q := (continuous_fst.prodMk (continuous_snd.mul continuous_const)).continuousAt
  exact ContinuousAt.comp (f := fun q : ℝ × ℝ => (q.1, q.2 * s i)) (g := fun q : ℝ × ℝ => windowTerm F q.1 q.2) (window_continuousAt h (mul_pos hq (hs i))) c

lemma windowSum_line (h : LogConcaveLaw F g ψ) {s : Fin K → ℝ} (hs : ∀ i, 0 < s i) (m : ℝ) {b : ℝ} (hb : 0 < b) : ContinuousAt (fun x => windowSum F s x b) m := by
  have c : ContinuousAt (fun x : ℝ => (x, b)) m := (continuous_id.prodMk continuous_const).continuousAt
  exact ContinuousAt.comp (f := fun x : ℝ => (x, b)) (g := fun q : ℝ × ℝ => windowSum F s q.1 q.2) (windowSum_continuousAt h hs (q := (m, b)) hb) c

/-- Enough units looked at once, for all ends. -/
lemma enough_units (h : LogConcaveLaw F g ψ) {m : ℝ} (hm : F m = 1 / 4) {s : Fin K → ℝ} (hs : ∀ i, 0 < s i) {b β : ℕ → ℝ} (hβ : ∀ j, 0 < β j)
    (hsum : ∀ j < K, windowSum F s m (β j) < windowSum F s m (b j) ∧ windowSum F s m (β (j + 1)) < windowSum F s m (b j)) :
    ∃ N1 : ℕ, ∀ N : ℕ, N1 ≤ N → ∀ j < K, ∀ x, N * lookTerm F x + windowSum F s x (β j) < N * lookTerm F m + windowSum F s m (b j) ∧
      N * lookTerm F x + windowSum F s x (β (j + 1)) < N * lookTerm F m + windowSum F s m (b j) := by
  have one : ∀ j, ∃ N1 : ℕ, ∀ N : ℕ, N1 ≤ N → j < K → ∀ x, N * lookTerm F x + windowSum F s x (β j) < N * lookTerm F m + windowSum F s m (b j) ∧
      N * lookTerm F x + windowSum F s x (β (j + 1)) < N * lookTerm F m + windowSum F s m (b j) := fun j => by
    by_cases hj : j < K
    · obtain ⟨n1, h1⟩ := pinned h hm (windowSum_line h hs m (hβ j)) (fun x => windowSum_nonpos h hs x (hβ j)) (hsum j hj).1
      obtain ⟨n2, h2⟩ := pinned h hm (windowSum_line h hs m (hβ (j + 1))) (fun x => windowSum_nonpos h hs x (hβ (j + 1))) (hsum j hj).2
      exact ⟨max n1 n2, fun N hN _ x => ⟨h1 N ((le_max_left _ _).trans hN) x, h2 N ((le_max_right _ _).trans hN) x⟩⟩
    · exact ⟨0, fun N _ h => absurd h hj⟩
  choose n hn using one
  exact ⟨(Finset.range K).sup n, fun N hN j hj => hn j N ((Finset.le_sup (Finset.mem_range.2 hj)).trans hN) hj⟩

lemma look_continuous (h : LogConcaveLaw F g ψ) : Continuous (lookTerm F) := by
  have c := law_continuous h
  exact (c.log fun x => (law_inside h x).1.ne').add (continuous_const.mul ((continuous_const.sub c).log fun x => (sub_pos.2 (law_inside h x).2).ne'))

/-- What the first group adds at the predictor `q.1` and the shape `q.2`. -/
noncomputable def groupValue (F : ℝ → ℝ) (s : Fin K → ℝ) (N : ℝ) (q : ℝ × ℝ) : ℝ := N * lookTerm F q.1 + windowSum F s q.1 q.2

lemma groupValue_continuousAt (h : LogConcaveLaw F g ψ) {s : Fin K → ℝ} (hs : ∀ i, 0 < s i) (N : ℝ) {q : ℝ × ℝ} (hq : 0 < q.2) : ContinuousAt (groupValue F s N) q := by
  have c0 : Continuous fun q : ℝ × ℝ => lookTerm F q.1 := (look_continuous h).comp continuous_fst
  have c : ContinuousAt (fun q : ℝ × ℝ => N * lookTerm F q.1) q := (continuous_const.mul c0).continuousAt
  exact c.add (windowSum_continuousAt h hs hq)

/-- On a closed and bounded part of a strip there is a highest place. -/
lemma strip_part (h : LogConcaveLaw F g ψ) {s : Fin K → ℝ} (hs : ∀ i, 0 < s i) (N : ℝ) {R b0 b1 : ℝ} (h0 : 0 < b0) {q0 : ℝ × ℝ} (hq0 : |q0.1| ≤ R ∧ b0 ≤ q0.2 ∧ q0.2 ≤ b1) :
    ∃ q : ℝ × ℝ, b0 ≤ q.2 ∧ q.2 ≤ b1 ∧ ∀ q', |q'.1| ≤ R → b0 ≤ q'.2 → q'.2 ≤ b1 → groupValue F s N q' ≤ groupValue F s N q := by
  have cont : ContinuousOn (groupValue F s N) (Icc (-R) R ×ˢ Icc b0 b1) := fun q hq => (groupValue_continuousAt h hs N (h0.trans_le hq.2.1)).continuousWithinAt
  have comp : IsCompact (Icc (-R) R ×ˢ Icc b0 b1) := isCompact_Icc.prod isCompact_Icc
  have hmem : q0 ∈ Icc (-R) R ×ˢ Icc b0 b1 := ⟨abs_le.1 hq0.1, hq0.2⟩
  obtain ⟨q, hq, hmax⟩ := comp.exists_isMaxOn ⟨q0, hmem⟩ cont
  refine ⟨q, hq.2.1, hq.2.2, fun q' k1 k2 k3 => ?_⟩
  have m' : q' ∈ Icc (-R) R ×ˢ Icc b0 b1 := ⟨abs_le.1 k1, k2, k3⟩
  exact hmax m'

/-- The highest place of one strip, for the units of the first group. -/
lemma strip_top (h : LogConcaveLaw F g ψ) {s : Fin K → ℝ} (hs : ∀ i, 0 < s i) {N m b b0 b1 : ℝ} (hN : 1 ≤ N) (h0 : 0 < b0) (h1 : b0 < b) (h2 : b < b1)
    (low : ∀ x, groupValue F s N (x, b0) < groupValue F s N (m, b) ∧ groupValue F s N (x, b1) < groupValue F s N (m, b)) :
    ∃ q : ℝ × ℝ, b0 < q.2 ∧ q.2 < b1 ∧ groupValue F s N (m, b) ≤ groupValue F s N q ∧ ∀ x b', b0 ≤ b' → b' ≤ b1 → groupValue F s N (x, b') ≤ groupValue F s N q := by
  obtain ⟨R, R0, hR⟩ := look_far h (min (groupValue F s N (m, b) / N) (lookTerm F m))
  have mR : |m| ≤ R := by by_contra hn; have := (hR m (not_le.1 hn)).trans_le (min_le_right _ _); exact lt_irrefl _ this
  obtain ⟨⟨x0, b'⟩, k0, k1, hmax⟩ := strip_part h hs N h0 (q0 := (m, b)) (R := R) (b1 := b1) ⟨mR, h1.le, h2.le⟩
  have k0 : b0 ≤ b' := k0
  have k1 : b' ≤ b1 := k1
  have top := hmax (m, b) mR h1.le h2.le
  refine ⟨(x0, b'), lt_of_le_of_ne k0 fun e => ?_, lt_of_le_of_ne k1 fun e => ?_, top, fun x b' k1 k2 => ?_⟩
  · have e : b0 = b' := e
    subst e; exact absurd top (not_le.2 (low x0).1)
  · have e : b' = b1 := e
    subst e; exact absurd top (not_le.2 (low x0).2)
  · by_cases hx : |x| ≤ R
    · exact hmax (x, b') hx k1 k2
    · refine le_trans ?_ top
      have k := (hR _ (not_le.1 hx)).trans_le (min_le_left _ _)
      rw [lt_div_iff₀ (by linarith)] at k
      have w := windowSum_nonpos h hs x (h0.trans_le k1)
      have e : groupValue F s N (x, b') = N * lookTerm F x + windowSum F s x b' := rfl
      rw [e]; linarith

lemma half_best (h : LogConcaveLaw F g ψ) {m2 : ℝ} (hm2 : F m2 = 1 / 2) (z : ℝ) : log (F z) + log (1 - F z) ≤ log (F m2) + log (1 - F m2) := by
  obtain ⟨h1, h2⟩ := law_inside h z
  rw [hm2, ← log_mul h1.ne' (by linarith), ← log_mul (by norm_num) (by norm_num)]
  exact log_le_log (mul_pos h1 (by linarith)) (by nlinarith [sq_nonneg (F z - 1 / 2)])

/-- **Theorem 12** of truncated_regressions.rst, and without a limit for each law `F` with a density above 0: for every `K` there are rows of units found failed and units still running, with whole counts and covariates of full rank, and shapes
`0 < β 0 < β 1 < ...`, such that for each `j < K` the closed strip between `β j` and `β (j + 1)` has a parameter that is as high as any other of it, and higher than all at its two ends. -/
theorem more_peaks (h : LogConcaveLaw F g ψ) (K : ℕ) : ∃ (N : ℕ) (s : Fin K → ℝ) (β : ℕ → ℝ), 0 < N ∧ (∀ i, 0 < s i) ∧ (∀ j, 0 < β j ∧ β j < β (j + 1)) ∧ ∀ j < K, ∃ θ : (Fin 2 → ℝ) × ℝ, β j < θ.2 ∧ θ.2 < β (j + 1) ∧
    (∀ θ' : (Fin 2 → ℝ) × ℝ, β j ≤ θ'.2 → θ'.2 ≤ β (j + 1) → lawLik F g (peakRows N s) peakX θ' ≤ lawLik F g (peakRows N s) peakX θ) ∧
      ∀ θ' : (Fin 2 → ℝ) × ℝ, θ'.2 = β j ∨ θ'.2 = β (j + 1) → lawLik F g (peakRows N s) peakX θ' < lawLik F g (peakRows N s) peakX θ := by
  obtain ⟨m, hm⟩ := law_takes h (show (0 : ℝ) < 1 / 4 by norm_num) (by norm_num)
  obtain ⟨m2, hm2⟩ := law_takes h (show (0 : ℝ) < 1 / 2 by norm_num) (by norm_num)
  obtain ⟨s, b, β, hs, hβ, hsum⟩ := scales h hm K
  obtain ⟨N1, hN1⟩ := enough_units h hm hs (fun j => (hβ j).1) hsum
  have Nr : (1 : ℝ) ≤ (N1 + 1 : ℕ) := by push_cast; linarith [Nat.cast_nonneg (α := ℝ) N1]
  refine ⟨N1 + 1, s, β, Nat.succ_pos _, hs, fun j => ⟨(hβ j).1, (hβ j).2.1.trans (hβ j).2.2⟩, fun j hj => ?_⟩
  have low := hN1 (N1 + 1) (Nat.le_succ _) j hj
  obtain ⟨b0, b1, b2⟩ := hβ j
  obtain ⟨q, q1, q2, top, hmax⟩ := strip_top h hs Nr b0 b1 b2 low
  have value : lawLik F g (peakRows (N1 + 1) s) peakX (![q.1, m2 - q.1], q.2) = groupValue F s (N1 + 1 : ℕ) q + (log (F m2) + log (1 - F m2)) := by
    rw [peakRows_lik]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, add_sub_cancel, groupValue]
  refine ⟨(![q.1, m2 - q.1], q.2), q1, q2, fun θ' h1 h2 => ?_, fun θ' he => ?_⟩
  · rw [value, peakRows_lik]
    exact add_le_add (hmax _ _ h1 h2) (half_best h hm2 _)
  · rw [value, peakRows_lik]
    refine add_lt_add_of_lt_of_le (lt_of_lt_of_le ?_ top) (half_best h hm2 _)
    rcases he with he | he <;> rw [he]
    · exact (low _).1
    · exact (low _).2

/-- **Theorem 12** of truncated_regressions.rst for each of the three laws, as peaks: `K` parameters, no two with the same shape, that are each as high as every parameter near them. -/
theorem more_peaks_three_laws (K : ℕ) :
    (∃ (N : ℕ) (s : Fin K → ℝ), 0 < N ∧ (∀ i, 0 < s i) ∧ ∃ θ : Fin K → (Fin 2 → ℝ) × ℝ, StrictMono (fun j => (θ j).2) ∧ ∀ j, 0 < (θ j).2 ∧ IsLocalMax (lawLik (fun z => 1 - exp (-exp z)) (fun z => exp (z - exp z)) (peakRows N s) peakX) (θ j)) ∧
    (∃ (N : ℕ) (s : Fin K → ℝ), 0 < N ∧ (∀ i, 0 < s i) ∧ ∃ θ : Fin K → (Fin 2 → ℝ) × ℝ, StrictMono (fun j => (θ j).2) ∧ ∀ j, 0 < (θ j).2 ∧ IsLocalMax (lawLik normF normDens (peakRows N s) peakX) (θ j)) ∧
    ∃ (N : ℕ) (s : Fin K → ℝ), 0 < N ∧ (∀ i, 0 < s i) ∧ ∃ θ : Fin K → (Fin 2 → ℝ) × ℝ, StrictMono (fun j => (θ j).2) ∧ ∀ j, 0 < (θ j).2 ∧ IsLocalMax (lawLik logisF (fun z => logisF z * (1 - logisF z)) (peakRows N s) peakX) (θ j) := by
  have key : ∀ {F g ψ : ℝ → ℝ}, LogConcaveLaw F g ψ → ∃ (N : ℕ) (s : Fin K → ℝ), 0 < N ∧ (∀ i, 0 < s i) ∧ ∃ θ : Fin K → (Fin 2 → ℝ) × ℝ, StrictMono (fun j => (θ j).2) ∧
      ∀ j, 0 < (θ j).2 ∧ IsLocalMax (lawLik F g (peakRows N s) peakX) (θ j) := fun {F g ψ} h => by
    obtain ⟨N, s, β, hN, hs, hβ, hp⟩ := more_peaks h K
    choose θ h1 h2 h3 _ using fun j : Fin K => hp j j.2
    have mono : StrictMono β := strictMono_nat_of_lt_succ fun j => (hβ j).2
    refine ⟨N, s, hN, hs, θ, fun i j hij => ?_, fun j => ⟨(hβ j).1.trans (h1 j), ?_⟩⟩
    · exact (h2 i).trans_le ((mono.monotone (Nat.succ_le_of_lt hij)).trans (h1 j).le)
    · have o : ∀ᶠ θ' : (Fin 2 → ℝ) × ℝ in 𝓝 (θ j), θ'.2 ∈ Ioo (β j) (β (j + 1)) := continuous_snd.continuousAt.eventually (Ioo_mem_nhds (h1 j) (h2 j))
      exact o.mono fun θ' h' => h3 j θ' h'.1.le h'.2.le
  exact ⟨key sev_peaked.toLogConcaveLaw, key norm_tame.toLogConcaveLaw, key logis_tame.toLogConcaveLaw⟩

#print axioms more_peaks
#print axioms more_peaks_three_laws

end Surpyval.TruncatedRegressions
