import SurpyvalProofs.CountsNegBinExists

/-!
# Counts that are seen exactly, and the NegativeBinomial at their mean

For **Theorem 4** of `docs/proofs/counts.rst`.

* `tally rows u` is `∑ n u(y)` over the rows, with the count `y` of each; `logLik_seen`: the log-likelihood is `tally` of the log mass.
* `atMean rows r`: the log-likelihood of the NegativeBinomial with the size `r` and the mean of the counts. No other `p` is better with that `r` (`negBin_le_atMean`). It has the slope `N` times `rise` (`atMean_deriv`), and tends to that of the Poisson at the mean of the counts as `r → ∞` (`atMean_far`).
* `rise_step`: what `rise` loses from `r` to `r + 1`.
-/

open Real Set Filter Topology

namespace Surpyval.CountsSeen

open CountsDefinitions CountsOneNumber CountsPoisson CountsLaws CountsMembers CountsPoissonGeometric CountsNegBinExists

variable {rows : List Row}

/-- The sum of `n u(y)` tally the rows. -/
noncomputable def tally (rows : List Row) (u : ℕ → ℝ) : ℝ := (rows.map fun r => r.n * u r.s).sum

lemma tally_add (u v : ℕ → ℝ) : tally rows (fun y => u y + v y) = tally rows u + tally rows v := by
  unfold tally
  induction rows with
  | nil => simp
  | cons r k ih => simp only [List.map_cons, List.sum_cons, ih]; ring

lemma tally_smul (a : ℝ) (u : ℕ → ℝ) : tally rows (fun y => a * u y) = a * tally rows u := by
  unfold tally
  induction rows with
  | nil => simp
  | cons r k ih => simp only [List.map_cons, List.sum_cons, ih]; ring

lemma tally_one : tally rows (fun _ => 1) = units rows := by simp [tally, units]

lemma tally_self : tally rows (fun y => y) = survived rows := rfl

lemma tally_mono (hr : PlainRows rows) {u v : ℕ → ℝ} (h : ∀ y, u y ≤ v y) : tally rows u ≤ tally rows v :=
  List.sum_le_sum fun r m => mul_le_mul_of_nonneg_left (h _) (hr.legal r m).weight.le

lemma tally_deriv {U : ℝ → ℕ → ℝ} {d : ℕ → ℝ} {t : ℝ} (h : ∀ y, HasDerivAt (fun t => U t y) (d y) t) : HasDerivAt (fun t => tally rows (U t)) (tally rows d) t := by
  unfold tally
  induction rows with
  | nil => simpa using hasDerivAt_const t (0:ℝ)
  | cons r k ih => simp only [List.map_cons, List.sum_cons]; exact ((h r.s).const_mul r.n).add ih

lemma tally_tendsto {X : Type*} {l : Filter X} {U : X → ℕ → ℝ} {v : ℕ → ℝ} (h : ∀ y, Tendsto (fun x => U x y) l (𝓝 (v y))) : Tendsto (fun x => tally rows (U x)) l (𝓝 (tally rows v)) := by
  unfold tally
  induction rows with
  | nil => simpa using tendsto_const_nhds
  | cons r k ih => simp only [List.map_cons, List.sum_cons]; exact ((h r.s).const_mul r.n).add ih

lemma logLik_seen (hr : PlainRows rows) (hs : AllSeen rows) (f : ℕ → ℝ) : logLik rows f = tally rows fun y => log (f y) := by
  rw [logLik_eq hr]; unfold tally
  rw [List.map_congr_left fun r m => by rw [hs r m, chance_coe, Finset.Icc_self, Finset.sum_singleton]]

lemma units_pos (hr : PlainRows rows) (hne : rows ≠ []) : 0 < units rows := List.sum_pos _ (by simpa using fun r m => (hr.legal r m).weight) (by simpa using hne)

/-- The mean of the counts. -/
noncomputable def meanCount (rows : List Row) : ℝ := survived rows / units rows

/-- The variance of the counts, divided by their number. -/
noncomputable def varCount (rows : List Row) : ℝ := tally rows (fun y => ((y:ℝ) - meanCount rows) ^ 2) / units rows

lemma survived_eq (hu : 0 < units rows) : survived rows = units rows * meanCount rows := by unfold meanCount; field_simp

lemma squares (hu : 0 < units rows) : tally rows (fun y => (y:ℝ) ^ 2) = units rows * (varCount rows + meanCount rows ^ 2) := by
  have e : (fun y : ℕ => ((y:ℝ) - meanCount rows) ^ 2) = fun y : ℕ => (y:ℝ) ^ 2 + (-(2 * meanCount rows) * (y:ℝ) + meanCount rows ^ 2 * 1) := by ext y; ring
  have h : tally rows (fun y => ((y:ℝ) - meanCount rows) ^ 2) = units rows * varCount rows := by unfold varCount; field_simp
  rw [e, tally_add, tally_add, tally_smul, tally_smul, tally_one, tally_self, survived_eq hu] at h
  linarith

/-! ## At the mean of the counts -/

variable {m r : ℝ}

lemma at_mean_mem (hm : 0 < m) (hr : 0 < r) : (r, r / (r + m)) ∈ NegSet := ⟨hr, by positivity, by show r / (r + m) < 1; rw [div_lt_one (by positivity)]; linarith⟩

/-- The log mass of the NegativeBinomial. -/
lemma log_negBin {p : ℝ} (hr : 0 < r) (h0 : 0 < p) (h1 : p < 1) (y : ℕ) : log (negBin r p y) = log (front r y) + (r * log p + y * log (1 - p)) := by
  rw [negBin_eq_front, log_mul (front_pos hr y).ne' (mul_pos (rpow_pos_of_pos h0 _) (pow_pos (sub_pos.2 h1) _)).ne', log_mul (rpow_pos_of_pos h0 _).ne' (pow_pos (sub_pos.2 h1) _).ne', log_rpow h0, log_pow]

/-- The log-likelihood with the size `r` and the mean `m`. -/
noncomputable def atMean (rows : List Row) (m r : ℝ) : ℝ := logLik rows (negBin r (r / (r + m)))

/-- With the size `r` no `p` is better than that with the mean of the counts. -/
lemma negBin_le_atMean (hr : PlainRows rows) (hs : AllSeen rows) (hne : rows ≠ []) (hm : 0 < meanCount rows) {r p : ℝ} (h : (r, p) ∈ NegSet) :
    logLik rows (negBin r p) ≤ atMean rows (meanCount rows) r := by
  have hu := units_pos hr hne
  obtain ⟨h0, h1, h2⟩ := h
  simp only at h0 h1 h2
  obtain ⟨-, k1, k2⟩ := at_mean_mem hm h0
  simp only at k1 k2
  have e : ∀ p, 0 < p → p < 1 → logLik rows (negBin r p) = tally rows (fun y => log (front r y)) + units rows * (r * log p + meanCount rows * log (1 - p)) := by
    intro p h1 h2
    rw [logLik_seen hr hs]
    simp only [log_negBin h0 h1 h2]
    have : (fun y : ℕ => log (front r y) + (r * log p + (y:ℝ) * log (1 - p))) = fun y : ℕ => log (front r y) + (r * log p * 1 + log (1 - p) * (y:ℝ)) := by ext y; ring
    rw [this, tally_add, tally_add, tally_smul, tally_smul, tally_one, tally_self, survived_eq hu]; ring
  rw [atMean, e p h1 h2, e _ k1 k2]
  set m := meanCount rows
  have q := sub_pos.2 h2
  have q' := sub_pos.2 k2
  have t1 := log_le_sub_one_of_pos (div_pos h1 k1)
  have t2 := log_le_sub_one_of_pos (div_pos q q')
  rw [log_div h1.ne' k1.ne'] at t1
  rw [log_div q.ne' q'.ne'] at t2
  have e2 : 1 - r / (r + m) = m / (r + m) := by field_simp; ring
  have s1 := mul_le_mul_of_nonneg_left t1 h0.le
  have s2 := mul_le_mul_of_nonneg_left t2 hm.le
  have s3 : r * (p / (r / (r + m)) - 1) + m * ((1 - p) / (1 - r / (r + m)) - 1) = 0 := by rw [e2]; field_simp; ring
  have : r * log p + m * log (1 - p) ≤ r * log (r / (r + m)) + m * log (1 - r / (r + m)) := by linarith
  nlinarith

/-- The slope of `atMean`, for one unit. -/
noncomputable def rise (rows : List Row) (r : ℝ) : ℝ := tally rows (fun y => ∑ j ∈ Finset.range y, 1 / (r + j)) / units rows - log (1 + meanCount rows / r)

lemma atMean_deriv (hr : PlainRows rows) (hs : AllSeen rows) (hne : rows ≠ []) (hm : 0 < meanCount rows) {r : ℝ} (h0 : 0 < r) :
    HasDerivAt (atMean rows (meanCount rows)) (units rows * rise rows r) r := by
  have hu := units_pos hr hne
  set m := meanCount rows with hmd
  have each : ∀ y : ℕ, HasDerivAt (fun r => ∑ j ∈ Finset.range y, (log (r + j) - log (j + 1)) + (r * (log r - log (r + m)) + (y:ℝ) * (log m - log (r + m))))
      (∑ j ∈ Finset.range y, 1 / (r + j) + ((log r - log (r + m) + r * (r⁻¹ - 1 / (r + m))) * 1 + -(1 / (r + m)) * (y:ℝ))) r := by
    intro y
    have h1 : 0 < r + m := by positivity
    have l1 := hasDerivAt_log h0.ne'
    have l2 : HasDerivAt (fun r => log (r + m)) (1 / (r + m)) r := ((hasDerivAt_id r).add_const m).log h1.ne'
    have l3 : HasDerivAt (fun r => ∑ j ∈ Finset.range y, (log (r + j) - log ((j:ℝ) + 1))) (∑ j ∈ Finset.range y, 1 / (r + j)) r :=
      HasDerivAt.fun_sum fun j _ => (((hasDerivAt_id r).add_const (j:ℝ)).log (by simp only [id]; positivity)).sub_const _
    refine (l3.add (((hasDerivAt_id r).mul (l1.sub l2)).add ((l2.const_sub (log m)).const_mul (y:ℝ)))).congr_deriv ?_
    simp only [id, Pi.sub_apply]; ring
  have h2 := tally_deriv (rows := rows) each
  have e1 : atMean rows m =ᶠ[𝓝 r] fun r => tally rows fun y => ∑ j ∈ Finset.range y, (log (r + j) - log (j + 1)) + (r * (log r - log (r + m)) + (y:ℝ) * (log m - log (r + m))) := by
    filter_upwards [lt_mem_nhds h0] with r h0
    have h1 : 0 < r + m := by positivity
    obtain ⟨-, k1, k2⟩ := at_mean_mem hm h0
    rw [atMean, logLik_seen hr hs]
    congr 1; ext y
    have e2 : 1 - r / (r + m) = m / (r + m) := by field_simp; ring
    rw [log_negBin h0 k1 k2, e2, log_div h0.ne' h1.ne', log_div hm.ne' h1.ne', front, log_prod fun j _ => by positivity]
    congr 1
    exact Finset.sum_congr rfl fun j _ => log_div (by positivity) (by positivity)
  refine (h2.congr_of_eventuallyEq e1).congr_deriv ?_
  rw [tally_add, tally_add, tally_smul, tally_smul, tally_one, tally_self, survived_eq hu, rise, ← hmd]
  have h1 : 0 < r + m := by positivity
  have : 1 + m / r = (r + m) / r := by field_simp
  rw [this, log_div h1.ne' h0.ne']
  field_simp; ring

/-- `atMean` tends to the log-likelihood of the Poisson. -/
lemma atMean_far (hr : PlainRows rows) (hm : 0 < m) {r : ℝ} (h0 : 0 < r) : Tendsto (fun n : ℕ => atMean rows m (r + n)) atTop (𝓝 (logLik rows (poisson m))) := by
  have far : Tendsto (fun n : ℕ => r + n) atTop atTop := tendsto_atTop_add_const_left _ _ tendsto_natCast_atTop_atTop
  have far' : Tendsto (fun n : ℕ => r + n + m) atTop atTop := tendsto_atTop_add_const_right _ _ far
  have pos : ∀ n : ℕ, 0 < r + n := fun n => by positivity
  have mem := fun n => at_mean_mem hm (pos n)
  have hq : Tendsto (fun n : ℕ => 1 - (r + n) / (r + n + m)) atTop (𝓝 0) := by
    refine (tendsto_const_nhds.div_atTop far' : Tendsto (fun n : ℕ => m / (r + n + m)) atTop (𝓝 0)).congr fun n => ?_
    have : 0 < r + n + m := by have := pos n; positivity
    field_simp; ring
  have ha : Tendsto (fun n : ℕ => (r + n) * (1 - (r + n) / (r + n + m))) atTop (𝓝 m) := by
    have := (hq.const_mul m).const_sub m
    rw [mul_zero, sub_zero] at this
    refine this.congr fun n => ?_
    have : 0 < r + n + m := by have := pos n; positivity
    field_simp; ring
  have h1 := lik_tendsto hr (to_poisson (r := fun n => r + n) (p := fun n => (r + n) / (r + n + m)) mem ha hq)
  have lawP : Law (poisson m) := by have := Climber.law poisson_climber (log m); rwa [exp_log hm] at this
  have h2 := (continuousAt_log (lawP.lik_pos hr.legal).ne').tendsto.comp h1
  rw [lawP.log_lik hr.legal] at h2
  exact h2.congr fun n => (negBin_law (mem n).1 (mem n).2.1 (mem n).2.2).log_lik hr.legal

/-- `rise` tends to 0. -/
lemma rise_far {r : ℝ} : Tendsto (fun n : ℕ => rise rows (r + n)) atTop (𝓝 0) := by
  have far : Tendsto (fun n : ℕ => r + n) atTop atTop := tendsto_atTop_add_const_left _ _ tendsto_natCast_atTop_atTop
  have h1 : Tendsto (fun n : ℕ => tally rows fun y => ∑ j ∈ Finset.range y, 1 / (r + n + j)) atTop (𝓝 (tally rows fun y => ∑ _j ∈ Finset.range y, 0)) :=
    tally_tendsto fun y => tendsto_finsetSum _ fun j _ => tendsto_const_nhds.div_atTop (tendsto_atTop_add_const_right _ _ far)
  have h2 := ((tendsto_const_nhds.div_atTop far : Tendsto (fun n : ℕ => meanCount rows / (r + n)) atTop (𝓝 0)).const_add 1).log (by simp)
  have h3 := (h1.div_const (units rows)).sub h2
  simpa [tally, rise] using h3

/-- What `rise` loses from `r` to `r + 1`. -/
lemma rise_step (hm : 0 < meanCount rows) {r : ℝ} (h0 : 0 < r) :
    rise rows r - rise rows (r + 1) = tally rows (fun y => y / (r + y)) / units rows / r - log (1 + meanCount rows / (r * (r + 1 + meanCount rows))) := by
  set m := meanCount rows with hmd
  have e1 : tally rows (fun y => ∑ j ∈ Finset.range y, 1 / (r + j)) = tally rows (fun y => ∑ j ∈ Finset.range y, 1 / (r + 1 + j)) + 1 / r * tally rows (fun y => y / (r + y)) := by
    rw [← tally_smul, ← tally_add]
    congr 1; ext y
    induction y with
    | zero => simp
    | succ y ih =>
      rw [Finset.sum_range_succ, ih, Finset.sum_range_succ]
      have : 0 < r + y := by positivity
      push_cast; field_simp; ring
  have e2 : log (1 + m / r) = log (1 + m / (r + 1)) + log (1 + m / (r * (r + 1 + m))) := by
    rw [← log_mul (by positivity) (by positivity)]
    congr 1; field_simp; ring
  rw [rise, rise, ← hmd, e1, e2]; ring

end Surpyval.CountsSeen
