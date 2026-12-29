import SurpyvalProofs.CountsSeen

/-!
# When every count is seen exactly, there is a best NegativeBinomial exactly if the counts vary more than a Poisson

**Theorem 4** of `docs/proofs/counts.rst`: `negBin_seen_iff`. `varCount` is the variance divided by the number of units, `meanCount` the mean.

The proof is not the page's. The slope of the log-likelihood in `r`, at the best `p` for each `r`, tends to 0 as `r → ∞`. From `r` to `r + 1` it always falls if the variance is at most the mean (`rise_falls`), so it is above 0 everywhere and the Poisson is above every member. If the variance is above the mean it rises from some `r` on (`rise_climbs`),
so it is below 0 there, and those members are above the Poisson.
-/

open Real Set Filter Topology

namespace Surpyval.CountsNegBinSeen

open CountsDefinitions CountsOneNumber CountsPoisson CountsLaws CountsMembers CountsPoissonGeometric CountsNegBinExists CountsSeen

variable {rows : List Row}

lemma rise_falls (hr : PlainRows rows) (hu : 0 < units rows) (hm : 0 < meanCount rows) (hv : varCount rows ≤ meanCount rows) {r : ℝ} (h0 : 0 < r) : rise rows (r + 1) < rise rows r := by
  have h := rise_step hm h0
  have sq := squares hu
  set m := meanCount rows with hmd
  set c := r + 1 + m with hc
  have hc0 : 0 < c := by positivity
  -- `y / (r + y)` is above its tangent at `y = 1 + m`, times `y`
  have tang : ∀ y : ℕ, (1 / c + (1 + m) / c ^ 2) * (y:ℝ) + -(1 / c ^ 2) * (y:ℝ) ^ 2 ≤ y / (r + y) := by
    intro y
    have hy : 0 < r + y := by positivity
    have : (y:ℝ) / (r + y) - ((1 / c + (1 + m) / c ^ 2) * (y:ℝ) + -(1 / c ^ 2) * (y:ℝ) ^ 2) = y * (y - (1 + m)) ^ 2 / ((r + y) * c ^ 2) := by
      rw [hc]; field_simp; ring
    have h2 : 0 ≤ (y:ℝ) * (y - (1 + m)) ^ 2 / ((r + y) * c ^ 2) := by positivity
    linarith
  have h1 := tally_mono hr tang
  rw [tally_add, tally_smul, tally_smul, tally_self, survived_eq hu, sq] at h1
  have h2 : m / c ≤ tally rows (fun y => y / (r + y)) / units rows := by
    rw [le_div_iff₀ hu]
    refine le_trans ?_ h1
    have : (1 / c + (1 + m) / c ^ 2) * (units rows * m) + -(1 / c ^ 2) * (units rows * (varCount rows + m ^ 2)) - m / c * units rows = units rows * (m - varCount rows) / c ^ 2 := by
      field_simp; ring
    have h3 : 0 ≤ units rows * (m - varCount rows) / c ^ 2 := div_nonneg (mul_nonneg hu.le (by linarith)) (by positivity)
    linarith
  have h3 := div_le_div_of_nonneg_right h2 h0.le
  have h4 : 0 < m / (r * c) := by positivity
  have h5 := log_lt_sub_one_of_pos (show 0 < 1 + m / (r * c) by positivity) (by linarith)
  have h6 : m / c / r = m / (r * c) := by field_simp
  linarith

lemma rise_climbs (hu : 0 < units rows) (hm : 0 < meanCount rows) (hv : meanCount rows < varCount rows) : ∃ R, 0 < R ∧ ∀ r, R ≤ r → rise rows r < rise rows (r + 1) := by
  set m := meanCount rows with hmd
  -- `r` times the two sides, less what they have in common
  have l1 : Tendsto (fun r : ℝ => tally rows (fun y => (y:ℝ) ^ 2 * (r / (r + y)))) atTop (𝓝 (tally rows fun y => (y:ℝ) ^ 2 * 1)) := by
    refine tally_tendsto fun y => Tendsto.const_mul _ ?_
    have h := (tendsto_const_nhds.div_atTop (tendsto_atTop_add_const_right atTop (y:ℝ) tendsto_id) : Tendsto (fun r : ℝ => (y:ℝ) / (r + y)) atTop (𝓝 0)).const_sub 1
    rw [sub_zero] at h
    refine h.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with r hr
    have : 0 < r + y := by positivity
    field_simp; ring
  have l2 : Tendsto (fun r : ℝ => units rows * m * ((1 + m) * (r / (r + 1)) * (r / (r + m)) + m / (r + 1) * (r / (r + m)))) atTop (𝓝 (units rows * m * ((1 + m) * 1 * 1 + 0 * 1))) := by
    have g : ∀ a : ℝ, 0 < a → Tendsto (fun r : ℝ => r / (r + a)) atTop (𝓝 1) := by
      intro a ha
      have h := (tendsto_const_nhds.div_atTop (tendsto_atTop_add_const_right atTop a tendsto_id) : Tendsto (fun r : ℝ => a / (r + a)) atTop (𝓝 0)).const_sub 1
      rw [sub_zero] at h
      refine h.congr' ?_
      filter_upwards [eventually_gt_atTop 0] with r hr
      have : 0 < r + a := by positivity
      field_simp; ring
    have z : Tendsto (fun r : ℝ => m / (r + 1)) atTop (𝓝 0) := tendsto_const_nhds.div_atTop (tendsto_atTop_add_const_right atTop 1 tendsto_id)
    exact ((((g 1 one_pos).const_mul _).mul (g m hm)).add (z.mul (g m hm))).const_mul _
  have gap : units rows * m * ((1 + m) * 1 * 1 + 0 * 1) < tally rows fun y => (y:ℝ) ^ 2 * 1 := by
    simp only [mul_one, add_zero]
    rw [squares hu, ← hmd]; nlinarith
  obtain ⟨R, hR⟩ := eventually_atTop.1 ((l2.eventually_lt l1 gap).and (eventually_gt_atTop 0))
  refine ⟨max R 1, by positivity, fun r h => ?_⟩
  obtain ⟨h1, h0⟩ := hR r ((le_max_left _ _).trans h)
  have st := rise_step hm h0
  rw [← hmd] at st
  -- the mean of `y / (r + y)` is `(m - mean of y² r / (r + y) / r) / r`
  have e1 : tally rows (fun y => (y:ℝ) / (r + y)) = 1 / r * survived rows + -(1 / r ^ 2) * tally rows (fun y => (y:ℝ) ^ 2 * (r / (r + y))) := by
    rw [← tally_self, ← tally_smul, ← tally_smul, ← tally_add]
    congr 1; ext y
    have : 0 < r + y := by positivity
    field_simp; ring
  rw [survived_eq hu, ← hmd] at e1
  have h2 : tally rows (fun y => (y:ℝ) / (r + y)) / units rows / r < m / ((r + 1) * (r + m)) := by
    rw [div_div, div_lt_iff₀ (by positivity), e1]
    have h3 : 1 / r * (units rows * m) + -(1 / r ^ 2) * (units rows * m * ((1 + m) * (r / (r + 1)) * (r / (r + m)) + m / (r + 1) * (r / (r + m)))) = m / ((r + 1) * (r + m)) * (units rows * r) := by
      field_simp; ring
    have h4 : 0 < 1 / r ^ 2 := by positivity
    rw [← h3]; nlinarith
  -- `log (1 + x) ≥ x / (1 + x)`
  have h5 : m / ((r + 1) * (r + m)) ≤ log (1 + m / (r * (r + 1 + m))) := by
    have hx : 0 < 1 + m / (r * (r + 1 + m)) := by positivity
    have := log_le_sub_one_of_pos (inv_pos.2 hx)
    rw [log_inv] at this
    have e : 1 - (1 + m / (r * (r + 1 + m)))⁻¹ = m / ((r + 1) * (r + m)) := by
      have h7 : 1 + m / (r * (r + 1 + m)) = (r + 1) * (r + m) / (r * (r + 1 + m)) := by field_simp; ring
      rw [h7, inv_div]; field_simp; ring
    linarith
  linarith

/-- A sequence that falls at each step to its limit is above it. -/
lemma above_limit {u : ℕ → ℝ} {c : ℝ} (h : ∀ n, u (n + 1) < u n) (hl : Tendsto u atTop (𝓝 c)) : c < u 0 :=
  lt_of_le_of_lt ((strictAnti_nat_of_succ_lt h).antitone.le_of_tendsto hl 1) (h 0)

/-- With all counts 0 the mean and the variance are 0. -/
lemma mean_zero (hr : PlainRows rows) (hu : 0 < units rows) (h : meanCount rows ≤ 0) : (∀ r ∈ rows, ¬r.StartsLate) ∧ varCount rows = 0 ∧ meanCount rows = 0 := by
  have h0 : ∀ r ∈ rows, r.s = 0 := by
    by_contra hc
    push Not at hc
    obtain ⟨r, m, hs⟩ := hc
    have := List.sum_lt_sum (l := rows) (f := fun _ => (0:ℝ)) (g := fun r => r.n * (r.s:ℝ)) (fun r m => mul_nonneg (hr.legal r m).weight.le (by positivity))
      ⟨r, m, mul_pos (hr.legal r m).weight (by exact_mod_cast Nat.pos_of_ne_zero hs)⟩
    have h2 : 0 < survived rows := by simpa [survived] using this
    exact absurd (div_pos h2 hu) (not_lt.2 h)
  have m0 : meanCount rows = 0 := by
    have : survived rows = 0 := by unfold survived; rw [List.map_congr_left (g := fun _ => (0:ℝ)) fun r m => by simp [h0 r m]]; simp
    simp [meanCount, this]
  refine ⟨fun r m => by simp [Row.StartsLate, h0 r m], ?_, m0⟩
  have : tally rows (fun y => ((y:ℝ) - meanCount rows) ^ 2) = 0 := by unfold tally; rw [List.map_congr_left (g := fun _ => (0:ℝ)) fun r m => by simp [h0 r m, m0]]; simp
  simp [varCount, this]

lemma late_of_mean (hm : 0 < meanCount rows) : ∃ r ∈ rows, r.StartsLate := by
  by_contra hc
  push Not at hc
  have e : ∀ r ∈ rows, r.n * (r.s:ℝ) = 0 := by
    intro r m
    have h1 := hc r m
    unfold Row.StartsLate at h1
    have h2 : r.s = 0 := by omega
    simp [h2]
  have : survived rows = 0 := by unfold survived; rw [List.map_congr_left e]; simp
  simp [meanCount, this] at hm

/-- **Theorem 4** of counts.rst. When every count is seen exactly, there is a best NegativeBinomial exactly if the variance of the counts, divided by their number, is above their mean. -/
theorem negBin_seen_iff (hr : PlainRows rows) (hs : AllSeen rows) (hne : rows ≠ []) :
    (∃ x, Highest (fun x : ℝ × ℝ => lik rows (negBin x.1 x.2)) NegSet x) ↔ meanCount rows < varCount rows := by
  have hu := units_pos hr hne
  rcases le_or_gt (meanCount rows) 0 with h0 | hm
  · obtain ⟨h1, h2, h3⟩ := mean_zero hr hu h0
    rw [h2, h3]
    exact ⟨fun h => absurd h (negBin_none_certain hr hne (Or.inl h1)), fun h => absurd h (lt_irrefl _)⟩
  have lawP : Law (poisson (meanCount rows)) := by have := Climber.law poisson_climber (log (meanCount rows)); rwa [exp_log hm] at this
  have cast : ∀ (r : ℝ) (n : ℕ), r + ((n + 1 : ℕ) : ℝ) = r + n + 1 := fun r n => by push_cast; ring
  have late := late_of_mean hm
  rw [negBin_best_iff hr]
  constructor
  · rintro ⟨x, hx, h1, -⟩
    by_contra hv
    push Not at hv
    -- `rise` is above 0 everywhere
    have pos : ∀ r, 0 < r → 0 < rise rows r := fun r h0 => by
      have := above_limit (u := fun n : ℕ => rise rows (r + n)) (fun n => by rw [cast]; exact rise_falls hr hu hm hv (by positivity)) rise_far
      simpa using this
    have mono : StrictMonoOn (atMean rows (meanCount rows)) (Ioi 0) := by
      refine strictMonoOn_of_deriv_pos (convex_Ioi 0) (fun r h0 => (atMean_deriv hr hs hne hm h0).continuousAt.continuousWithinAt) fun r h0 => ?_
      rw [interior_Ioi] at h0
      rw [(atMean_deriv hr hs hne hm h0).deriv]; exact mul_pos hu (pos r h0)
    have below := above_limit (u := fun n : ℕ => -atMean rows (meanCount rows) (x.1 + n)) (fun n => by
      rw [cast]
      have h0 := hx.1
      exact neg_lt_neg (mono (show 0 < x.1 + n by positivity) (show 0 < x.1 + n + 1 by positivity) (lt_add_one _))) (atMean_far hr hm hx.1).neg
    simp only [Nat.cast_zero, add_zero, neg_lt_neg_iff] at below
    exact absurd (h1 _ hm.le) (not_le.2 (lik_lt_of_log (negBin_law hx.1 hx.2.1 hx.2.2) lawP hr.legal ((negBin_le_atMean hr hs hne hm hx).trans_lt below)))
  · intro hv
    obtain ⟨R, hR, hc⟩ := rise_climbs hu hm hv
    have neg : ∀ r, R ≤ r → rise rows r < 0 := fun r h => by
      have step : ∀ n : ℕ, -rise rows (r + ((n + 1 : ℕ) : ℝ)) < -rise rows (r + n) := fun n => by
        have : (0:ℝ) ≤ n := Nat.cast_nonneg n
        rw [cast]; exact neg_lt_neg (hc _ (by linarith))
      have := above_limit (u := fun n : ℕ => -rise rows (r + n)) step (rise_far (r := r)).neg
      simp at this; exact this
    have anti : StrictAntiOn (atMean rows (meanCount rows)) (Ici R) := by
      refine strictAntiOn_of_deriv_neg (convex_Ici R) (fun r h0 => (atMean_deriv hr hs hne hm (hR.trans_le h0)).continuousAt.continuousWithinAt) fun r h0 => ?_
      rw [interior_Ici] at h0
      rw [(atMean_deriv hr hs hne hm (hR.trans h0)).deriv]; exact mul_neg_of_pos_of_neg hu (neg r (le_of_lt h0))
    have above := above_limit (u := fun n : ℕ => atMean rows (meanCount rows) (R + n)) (fun n => by
      rw [cast]
      have : (0:ℝ) ≤ n := Nat.cast_nonneg n
      exact anti (show R ≤ R + n by linarith) (show R ≤ R + n + 1 by linarith) (lt_add_one _)) (atMean_far hr hm hR)
    simp only [Nat.cast_zero, add_zero] at above
    have mem := at_mean_mem hm hR
    have key := lik_lt_of_log lawP (negBin_law mem.1 mem.2.1 mem.2.2) hr.legal above
    refine ⟨_, mem, fun m h0 => ?_, fun hb => ?_⟩
    · rcases eq_or_ne m (meanCount rows) with rfl | hne'
      · exact key.le
      · exact ((poisson_mean hr hs late).2 m h0 hne').le.trans key.le
    · obtain ⟨r, m, hl⟩ := late
      exact absurd (show r.Ends by rw [Row.Ends, hs r m]; exact ENat.natCast_lt_top _) (hb r m hl)

end Surpyval.CountsNegBinSeen

#print axioms Surpyval.CountsNegBinSeen.negBin_seen_iff
