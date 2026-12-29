import SurpyvalProofs.CountsTwoStages

/-!
# With two stages there is always a best law for failures at known ages and units still running

**Theorem 10** of `docs/proofs/counts.rst`: `two_stages_best`. The best Exponential has the rate failures over time (`best_exponential`). A second stage whose rate is `1 / t` times as large makes every row likelier, for a small enough `t` (`second_stage_gains`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CountsTwoStagesBest

open CountsStages CountsStagesExist CountsTwoStages

variable {rows : List LifeRow}

/-- Every row is a failure at a known age or a unit still running. -/
def SeenOrRunning (rows : List LifeRow) : Prop := ∀ r ∈ rows, (∃ x n, r = .seen x n) ∨ ∃ l n, r = .after l n

/-- The weight of the failures. -/
noncomputable def failures (rows : List LifeRow) : ℝ := (rows.map fun | .seen _ n => n | _ => 0).sum

/-- The time watched. -/
noncomputable def timeSeen (rows : List LifeRow) : ℝ := (rows.map fun | .seen x n => n * x | .between _ _ _ => 0 | .after l n => n * l).sum

lemma rate_one (r : Fin 1 → ℝ) : (fun i => (r i)⁻¹) = (Fin.cons (r 0)⁻¹ Fin.elim0 : Fin 1 → ℝ) := by ext i; fin_cases i; rfl

/-- The likelihood of an Exponential. -/
lemma one_lik (hr : ∀ r ∈ rows, r.Legal) (hs : SeenOrRunning rows) {r : Fin 1 → ℝ} (h0 : 0 < r 0) : stageLik rows r = r 0 ^ failures rows * exp (-(r 0 * timeSeen rows)) := by
  unfold stageLik meanLik lifeLik failures timeSeen
  rw [rate_one]
  induction rows with
  | nil => simp
  | cons q t ih =>
    have ih := ih (fun p hp => hr p (by simp [hp])) fun p hp => hs p (by simp [hp])
    have hq := hr q (by simp)
    simp only [List.map_cons, List.prod_cons, List.sum_cons, ih]
    rcases hs q (by simp) with ⟨x, n, rfl⟩ | ⟨l, n, rfl⟩
    · simp only [LifeRow.chance, LifeRow.weight]
      rw [one_density h0 hq.1, mul_rpow h0.le (exp_pos _).le, ← exp_mul, rpow_add h0]
      rw [show -(r 0 * (n * x + (t.map _).sum)) = -(r 0 * x) * n + -(r 0 * (t.map _).sum) by ring, exp_add]; ring
    · simp only [LifeRow.chance, LifeRow.weight]
      rw [one_failBy h0 hq.1, sub_sub_cancel, ← exp_mul, zero_add]
      rw [show -(r 0 * (n * l + (t.map _).sum)) = -(r 0 * l) * n + -(r 0 * (t.map _).sum) by ring, exp_add]; ring

lemma counts_pos (hr : ∀ r ∈ rows, r.Legal) (hf : ∃ x n, LifeRow.seen x n ∈ rows) : 0 < failures rows ∧ 0 < timeSeen rows := by
  obtain ⟨x, n, m⟩ := hf
  have h := hr _ m
  have a := List.sum_lt_sum (l := rows) (f := fun _ => (0:ℝ)) (g := fun | .seen _ n => n | _ => 0) (fun r hr' => by have := hr r hr'; cases r <;> simp_all [LifeRow.Legal, le_of_lt]) ⟨_, m, h.2⟩
  have b := List.sum_lt_sum (l := rows) (f := fun _ => (0:ℝ)) (g := fun | .seen x n => n * x | .between _ _ _ => 0 | .after l n => n * l)
    (fun r hr' => by
      have := hr r hr'
      cases r with
      | seen x n => exact (mul_pos this.2 this.1).le
      | between l r n => exact le_rfl
      | after l n => exact (mul_pos this.2 this.1).le) ⟨_, m, mul_pos h.2 h.1⟩
  exact ⟨by simpa [failures] using a, by simpa [timeSeen] using b⟩

/-- The best rate of an Exponential is failures over time. -/
theorem best_exponential (hr : ∀ r ∈ rows, r.Legal) (hs : SeenOrRunning rows) (hf : ∃ x n, LifeRow.seen x n ∈ rows) {r : Fin 1 → ℝ} (h : r ∈ Rates 1) :
    stageLik rows r ≤ stageLik rows (fun _ : Fin 1 => failures rows / timeSeen rows) := by
  obtain ⟨F, T⟩ := counts_pos hr hf
  have h0 := h 0
  have hq : 0 < failures rows / timeSeen rows := div_pos F T
  rw [one_lik hr hs h0, one_lik hr hs hq]
  rw [← log_le_log_iff (by positivity) (by positivity), log_mul (by positivity) (exp_pos _).ne', log_mul (by positivity) (exp_pos _).ne', log_exp, log_exp, log_rpow h0, log_rpow hq]
  have := log_le_sub_one_of_pos (div_pos h0 hq)
  rw [log_div h0.ne' hq.ne'] at this
  have h1 := mul_le_mul_of_nonneg_left this F.le
  have h2 : failures rows * (r 0 / (failures rows / timeSeen rows) - 1) = r 0 * timeSeen rows - failures rows := by field_simp
  have h3 : failures rows / timeSeen rows * timeSeen rows = failures rows := by field_simp
  rw [h2] at h1; linarith

/-- A product whose factors all rise. -/
lemma lik_grows {k : ℕ} {F f F' f' : ℝ → ℝ} (h : ∀ r ∈ rows, r.Legal) (h1 : ∀ r ∈ rows, 0 < r.chance F f ∧ r.chance F f ≤ r.chance F' f') : 0 < lifeLik rows F f ∧ lifeLik rows F f ≤ lifeLik rows F' f' := by
  unfold lifeLik
  induction rows with
  | nil => simp
  | cons r t ih =>
    obtain ⟨a, b⟩ := ih (fun q hq => h q (by simp [hq])) fun q hq => h1 q (by simp [hq])
    obtain ⟨c, d⟩ := h1 r (by simp)
    have w := (Legal.weight_pos (h r (by simp))).le
    simp only [List.map_cons, List.prod_cons]
    have p := rpow_pos_of_pos c r.weight
    exact ⟨mul_pos p a, mul_le_mul (rpow_le_rpow c.le d w) b a.le (rpow_nonneg (c.le.trans d) _)⟩

/-- `exp (- a (1 / t - 1))` is below `t` for small `t`. -/
lemma small_second {a : ℝ} (ha : 0 < a) : ∀ᶠ t in 𝓝[>] (0:ℝ), exp (-(a * (1 / t - 1))) < t := by
  have h1 : Tendsto (fun t : ℝ => a * (1 / t)) (𝓝[>] 0) atTop := by simpa using tendsto_inv_nhdsGT_zero.const_mul_atTop ha
  have h2 := ((tendsto_pow_mul_exp_neg_atTop_nhds_zero 1).comp h1).const_mul (exp a / a)
  rw [mul_zero] at h2
  filter_upwards [h2.eventually (gt_mem_nhds one_pos), self_mem_nhdsWithin] with t ht t0
  have t0 : 0 < t := t0
  have e : exp a / a * ((a * (1 / t)) ^ 1 * exp (-(a * (1 / t)))) = exp (-(a * (1 / t - 1))) / t := by
    rw [show -(a * (1 / t - 1)) = a + -(a * (1 / t)) by ring, exp_add]; field_simp
  simp only [Function.comp, e] at ht
  rwa [div_lt_one t0] at ht

/-- The rates `r` and `r / t` as a pair. -/
lemma pair_split {r t : ℝ} (hr : 0 < r) (t0 : 0 < t) (t1 : t < 1) : ∃ u c, 0 < u ∧ -1 < c ∧ c < 1 ∧ c ≠ 0 ∧ u * (1 + c) = r / t ∧ u * (1 - c) = r := by
  refine ⟨r * (1 + t) / (2 * t), (1 - t) / (1 + t), by positivity, ?_, ?_, ?_, ?_, ?_⟩
  · rw [lt_div_iff₀ (by positivity)]; linarith
  · rw [div_lt_one (by positivity)]; linarith
  · exact (div_pos (by linarith) (by positivity)).ne'
  · field_simp; ring
  · field_simp; ring

/-- With `a = u (1 + c)` and `b = u (1 - c)`: the density and the chance to outlive, by the two exponentials. -/
lemma two_split {u c : ℝ} (hu : 0 < u) (hc : c ≠ 0) (x : ℝ) :
    u * (1 - c ^ 2) * exp (-(u * x)) * swell c (u * x) = u * (1 + c) * (u * (1 - c)) / (u * (1 + c) - u * (1 - c)) * (exp (-(u * (1 - c) * x)) - exp (-(u * (1 + c) * x))) ∧
      outlive c (u * x) = (u * (1 + c) * exp (-(u * (1 - c) * x)) - u * (1 - c) * exp (-(u * (1 + c) * x))) / (u * (1 + c) - u * (1 - c)) := by
  have e1 : exp (-(u * (1 - c) * x)) = exp (-(u * x)) * exp (c * (u * x)) := by rw [← exp_add]; congr 1; ring
  have e2 : exp (-(u * (1 + c) * x)) = exp (-(u * x)) * exp (-(c * (u * x))) := by rw [← exp_add]; congr 1; ring
  have e3 : u * (1 + c) - u * (1 - c) = 2 * u * c := by ring
  rw [e1, e2, e3, outlive, swell, ite_eq_right hc, sinh_eq, cosh_eq]
  constructor
  · field_simp; ring
  · field_simp; ring

/-- A short second stage makes every row at least as likely. -/
lemma second_stage_gains (hr : ∀ r ∈ rows, r.Legal) (hs : SeenOrRunning rows) {r : ℝ} (h0 : 0 < r) : ∃ q ∈ Rates 2, stageLik rows (fun _ : Fin 1 => r) ≤ stageLik rows q := by
  have small : ∀ᶠ t in 𝓝[>] (0:ℝ), ∀ q ∈ rows, ∀ x n, q = .seen x n → exp (-(r * x * (1 / t - 1))) < t := by
    have gen : ∀ k : List LifeRow, (∀ q ∈ k, q ∈ rows) → ∀ᶠ t in 𝓝[>] (0:ℝ), ∀ q ∈ k, ∀ x n, q = .seen x n → exp (-(r * x * (1 / t - 1))) < t := by
      intro k
      induction k with
      | nil => intro _; simp
      | cons q k ih =>
        intro hk
        have hq := hr q (hk q (by simp))
        have h1 : ∀ᶠ t in 𝓝[>] (0:ℝ), ∀ x n, q = .seen x n → exp (-(r * x * (1 / t - 1))) < t := by
          cases q with
          | seen x n =>
            filter_upwards [small_second (mul_pos h0 hq.1)] with t ht y m e
            injection e with e1 e2; subst e1; exact ht
          | between l r n => exact Eventually.of_forall fun t x n e => by simp at e
          | after l n => exact Eventually.of_forall fun t x n e => by simp at e
        filter_upwards [h1, ih fun p hp => hk p (by simp [hp])] with t a b p hp
        rcases List.mem_cons.1 hp with rfl | hp
        · exact a
        · exact b p hp
    exact gen rows fun _ h => h
  obtain ⟨t, ht, t0, t1⟩ := (small.and (Ioo_mem_nhdsGT one_pos : Ioo (0:ℝ) 1 ∈ 𝓝[>] 0)).exists
  obtain ⟨u, c, hu, c0, c1, cne, ea, eb⟩ := pair_split h0 t0 t1
  refine ⟨pair u c, pair_mem hu c0 c1, ?_⟩
  unfold stageLik meanLik
  rw [rate_one]
  refine (lik_grows (k := 0) hr fun q m => ?_).2
  have hq := hr q m
  have t' : 0 < 1 - t := by linarith
  have ab : r / t - r = r * (1 - t) / t := by field_simp
  rcases hs q m with ⟨x, n, rfl⟩ | ⟨l, n, rfl⟩
  · have h := ht _ m x n rfl
    simp only [LifeRow.chance]
    rw [one_density h0 hq.1, two_density hu c0 c1 hq.1, (two_split hu cne x).1, ea, eb, ab]
    refine ⟨by positivity, ?_⟩
    have e : exp (-(r / t * x)) = exp (-(r * x)) * exp (-(r * x * (1 / t - 1))) := by rw [← exp_add]; congr 1; field_simp; ring
    have e2 : r / t * r / (r * (1 - t) / t) = r / (1 - t) := by field_simp
    rw [e, e2, div_mul_eq_mul_div, le_div_iff₀ t']
    have p := exp_pos (-(r * x))
    have : r * exp (-(r * x)) * exp (-(r * x * (1 / t - 1))) ≤ r * exp (-(r * x)) * t := mul_le_mul_of_nonneg_left h.le (by positivity)
    linarith
  · simp only [LifeRow.chance]
    rw [one_failBy h0 hq.1, two_failBy hu c0 c1 hq.1, sub_sub_cancel, sub_sub_cancel, (two_split hu cne l).2, ea, eb, ab]
    refine ⟨exp_pos _, ?_⟩
    have h1 : exp (-(r / t * l)) ≤ exp (-(r * l)) := by
      refine exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_right ?_ hq.1.le))
      rw [le_div_iff₀ t0]; nlinarith
    have h2 : (r / t * exp (-(r * l)) - r * exp (-(r / t * l))) / (r * (1 - t) / t) = (exp (-(r * l)) - t * exp (-(r / t * l))) / (1 - t) := by field_simp
    rw [h2, le_div_iff₀ t']
    have := mul_le_mul_of_nonneg_left h1 t0.le
    linarith

/-- **Theorem 10** of counts.rst. With failures at known ages and units still running, at least one of them a failure, there is always a best law with two stages. -/
theorem two_stages_best (hr : ∀ r ∈ rows, r.Legal) (hs : SeenOrRunning rows) (hf : ∃ x n, LifeRow.seen x n ∈ rows) : ∃ r, Highest (stageLik (k := 2) rows) (Rates 2) r := by
  obtain ⟨F, T⟩ := counts_pos hr hf
  obtain ⟨q, hq, h⟩ := second_stage_gains hr hs (div_pos F T)
  have hfail : ∃ r ∈ rows, r.Failed := by obtain ⟨x, n, m⟩ := hf; exact ⟨_, m, trivial⟩
  exact (stages_best_iff (k := 1) hr hfail).2 ⟨q, hq, fun r' h' => (best_exponential hr hs hf h').trans h⟩

end Surpyval.CountsTwoStagesBest

#print axioms Surpyval.CountsTwoStagesBest.best_exponential
#print axioms Surpyval.CountsTwoStagesBest.two_stages_best
