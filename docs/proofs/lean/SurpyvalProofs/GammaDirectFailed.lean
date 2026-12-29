import SurpyvalProofs.GammaDirectLaw
import SurpyvalProofs.GammaDirectNewton

/-!
# The solved Gamma: every unit failed

Theorem 1 of `docs/proofs/gamma_direct.rst`, for the rows and the log-likelihood of SurPyval (`gammaLogLik`): failures at known ages with any weights above 0.
`meanAge` is their mean age `x̄` and `logGap` is `s = log x̄ - (mean of log x)`.

* `gamma_failed_one_best`: with two different ages there is one shape `k*` with `log k* - ψ(k*) = s`, and the Gamma with that shape and the mean `x̄` is higher than every other.
* `gamma_failed_steps`: Newton's steps in `u = 1 / k` from `2 s` fall and never pass the root, and by how much they are off.
* `gamma_failed_ceiling`: how far below the highest the log-likelihood is at any `u` at or above the root.
* `gamma_failed_one_age`: `s ≥ 0`; it is 0 only where all failures are at one age, and then no Gamma is the best.
-/

open Real Set Filter Topology

namespace Surpyval

/-- The age that a row names (the later one of two). -/
def Row.age (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => x
  | .running x => x
  | .failedBy x => x
  | .failedBetween _ b => b

/-- The row is a failure at a known age above 0, with nothing truncated and a weight above 0. -/
def Row.Failed (row : Row) : Prop := (∃ x, 0 < x ∧ row.seen = .failedAt x) ∧ row.Whole ∧ 0 < row.n

end Surpyval

namespace Surpyval.GammaDirectFailed

open GammaDirectDigamma GammaDirectNewton GammaDirectLaw

/-- The weight of all rows, `D`. -/
noncomputable def weight (rows : List Row) : ℝ := (rows.map Row.n).sum
/-- `∑ n x`. -/
noncomputable def ageSum (rows : List Row) : ℝ := (rows.map fun row => row.n * row.age).sum
/-- `∑ n log x`. -/
noncomputable def logSum (rows : List Row) : ℝ := (rows.map fun row => row.n * log row.age).sum
/-- The mean age `x̄`. -/
noncomputable def meanAge (rows : List Row) : ℝ := ageSum rows / weight rows
/-- `s = log x̄ - (mean of log x)`. -/
noncomputable def logGap (rows : List Row) : ℝ := log (meanAge rows) - logSum rows / weight rows

variable {rows : List Row}

lemma Failed.age_pos {row : Row} (h : row.Failed) : 0 < row.age := by
  obtain ⟨⟨x, hx, e⟩, -⟩ := h
  unfold Row.age; rw [e]; exact hx

lemma sum_pos' {f : Row → ℝ} (hne : rows ≠ []) (h : ∀ row ∈ rows, 0 < f row) : 0 < (rows.map f).sum :=
  List.sum_pos _ (fun x hx => by obtain ⟨row, hr, rfl⟩ := List.mem_map.1 hx; exact h row hr) (by simpa using hne)

/-- The log-likelihood of failures alone hangs on three sums. -/
lemma lik_eq (h : ∀ row ∈ rows, row.Failed) {k r : ℝ} (hk : 0 < k) (hr : 0 < r) :
    gammaLogLik rows k r = weight rows * (k * log r - log (Gamma k)) + (k - 1) * logSum rows - r * ageSum rows := by
  rw [gammaLogLik_whole (fun row hrow => (h row hrow).2.1) hk hr]
  unfold weight logSum ageSum
  induction rows with
  | nil => simp
  | cons row rest ih =>
    have hr0 := h row (by simp)
    have ih := ih fun row hrow => h row (by simp [hrow])
    simp only [List.map_cons, List.sum_cons]
    rw [ih]
    obtain ⟨⟨x, hx, e⟩, -⟩ := hr0
    have a : lawSeen (gammaDens k r) (gammaSurv k r) row = gammaDens k r x := by unfold lawSeen; rw [e]
    have b : row.age = x := by unfold Row.age; rw [e]
    rw [a, b, gamma_failed hk hr hx]; ring

section Sums

variable (h : ∀ row ∈ rows, row.Failed) (hne : rows ≠ [])

include h hne

lemma weight_pos : 0 < weight rows := sum_pos' hne fun row hr => (h row hr).2.2

lemma ageSum_pos : 0 < ageSum rows := sum_pos' hne fun row hr => mul_pos (h row hr).2.2 (Failed.age_pos (h row hr))

lemma meanAge_pos : 0 < meanAge rows := div_pos (ageSum_pos h hne) (weight_pos h hne)

/-- `D s = ∑ n (x / x̄ - 1 - log (x / x̄))`. -/
lemma logGap_sum : weight rows * logGap rows = (rows.map fun row => row.n * (row.age / meanAge rows - 1 - log (row.age / meanAge rows))).sum := by
  have hw := weight_pos h hne
  have hm := meanAge_pos h hne
  have key : ∀ m : ℝ, 0 < m → (rows.map fun row => row.n * (row.age / m - 1 - log (row.age / m))).sum = ageSum rows / m - weight rows - logSum rows + log m * weight rows := by
    intro m hm0
    clear hne hw hm
    unfold ageSum weight logSum
    induction rows with
    | nil => simp
    | cons row rest ih =>
      have ih := ih (fun row hrow => h row (by simp [hrow]))
      simp only [List.map_cons, List.sum_cons]
      rw [ih, log_div (Failed.age_pos (h row (by simp))).ne' hm0.ne']; ring
  have e : ageSum rows / meanAge rows = weight rows := by unfold meanAge; have := (ageSum_pos h hne).ne'; field_simp
  rw [key _ hm, e]; unfold logGap; field_simp; ring

omit hne in
lemma term_nonneg {row : Row} (hr : row ∈ rows) {m : ℝ} (hm : 0 < m) : 0 ≤ row.n * (row.age / m - 1 - log (row.age / m)) := by
  have a := log_le_sub_one_of_pos (div_pos (Failed.age_pos (h row hr)) hm)
  exact mul_nonneg (h row hr).2.2.le (by linarith)

/-- `s` is not below 0. -/
lemma logGap_nonneg : 0 ≤ logGap rows := by
  have a : 0 ≤ weight rows * logGap rows := by
    rw [logGap_sum h hne]
    exact List.sum_nonneg fun x hx => by obtain ⟨row, hr, rfl⟩ := List.mem_map.1 hx; exact term_nonneg h hr (meanAge_pos h hne)
  exact nonneg_of_mul_nonneg_right a (weight_pos h hne)

/-- It is 0 only where every failure is at the mean age. -/
lemma logGap_zero (h0 : logGap rows = 0) : ∀ row ∈ rows, row.age = meanAge rows := by
  intro row hr
  have hm := meanAge_pos h hne
  have e := logGap_sum h hne
  rw [h0, mul_zero] at e
  have z := List.single_le_sum (l := rows.map fun row => row.n * (row.age / meanAge rows - 1 - log (row.age / meanAge rows)))
    (fun x hx => by obtain ⟨row, hr, rfl⟩ := List.mem_map.1 hx; exact term_nonneg h hr hm) _ (List.mem_map_of_mem hr)
  have z := le_antisymm (z.trans e.symm.le) (term_nonneg h hr hm)
  have z := (mul_eq_zero.1 z).resolve_left (h row hr).2.2.ne'
  have p := div_pos (Failed.age_pos (h row hr)) hm
  by_contra hd
  have : log (row.age / meanAge rows) < row.age / meanAge rows - 1 := log_lt_sub_one_of_pos p fun h1 => hd ((div_eq_one_iff_eq hm.ne').1 h1)
  linarith

/-- With two different ages it is above 0. -/
lemma logGap_pos (two : ∃ a ∈ rows, ∃ b ∈ rows, a.age ≠ b.age) : 0 < logGap rows := by
  refine lt_of_le_of_ne (logGap_nonneg h hne) fun h0 => ?_
  obtain ⟨a, ha, b, hb, hab⟩ := two
  exact hab ((logGap_zero h hne h0.symm a ha).trans (logGap_zero h hne h0.symm b hb).symm)

/-- The log-likelihood at the shape `k` and the mean `x̄`. -/
lemma lik_mean {k : ℝ} (hk : 0 < k) : gammaLogLik rows k (k / meanAge rows) =
    weight rows * (k * log k - log (Gamma k) - k - k * logGap rows) - logSum rows := by
  have hw := weight_pos h hne
  have hm := meanAge_pos h hne
  have e : k / meanAge rows * ageSum rows = k * weight rows := by unfold meanAge; have := (ageSum_pos h hne).ne'; field_simp
  rw [lik_eq h hk (div_pos hk hm), e, log_div hk.ne' hm.ne']; unfold logGap; field_simp; ring

/-- For a given shape the mean `x̄` is the best, and no other rate is as good. -/
lemma lik_lt_mean {k r : ℝ} (hk : 0 < k) (hr : 0 < r) (hd : r ≠ k / meanAge rows) : gammaLogLik rows k r < gammaLogLik rows k (k / meanAge rows) := by
  have hw := weight_pos h hne
  have hm := meanAge_pos h hne
  have hm' := div_pos hk hm
  have e1 : ageSum rows = weight rows * meanAge rows := by unfold meanAge; field_simp
  have l := log_lt_sub_one_of_pos (div_pos hr hm') fun h1 => hd ((div_eq_one_iff_eq hm'.ne').1 h1)
  rw [log_div hr.ne' hm'.ne'] at l
  have e2 : k * (r / (k / meanAge rows)) = r * meanAge rows := by field_simp
  have e3 : k * (k / meanAge rows * meanAge rows / k) = k := by field_simp
  rw [lik_eq h hk hr, lik_eq h hk hm', e1]
  have : k * (log r - log (k / meanAge rows)) < r * meanAge rows - k := by have := mul_lt_mul_of_pos_left l hk; linarith
  have e4 : k / meanAge rows * (weight rows * meanAge rows) = weight rows * k := by field_simp
  rw [e4]; nlinarith

end Sums

/-- The part of the log-likelihood at the mean `x̄` that hangs on the shape, for one unit. -/
noncomputable def shapePart (s k : ℝ) : ℝ := k * log k - log (Gamma k) - k - k * s

lemma hasDerivAt_shapePart (s : ℝ) {k : ℝ} (hk : 0 < k) : HasDerivAt (shapePart s) (gap k - s) k := by
  have d := (((((hasDerivAt_id k).mul (hasDerivAt_log hk.ne')).sub (hasDerivAt_logGamma hk)).sub (hasDerivAt_id k)).sub ((hasDerivAt_id k).mul_const s))
  refine d.congr_deriv ?_
  simp [gap, hk.ne']; ring

lemma strictAntiOn_gap : StrictAntiOn gap (Ioi 0) := by
  intro a ha b hb hab
  have ha : 0 < a := ha
  have hb : 0 < b := hb
  have e : ∀ x, side (1 / x) = gap x := fun x => by unfold side; rw [one_div_one_div]
  rw [← e a, ← e b]
  exact strictMonoOn_side (one_div_pos.2 hb) (one_div_pos.2 ha) (one_div_lt_one_div_of_lt ha hab)

/-- Every other shape is lower. -/
lemma shapePart_lt {s k k' : ℝ} (hk : 0 < k) (hk' : 0 < k') (hroot : gap k = s) (hne : k' ≠ k) : shapePart s k' < shapePart s k := by
  have c : ∀ x, 0 < x → ContinuousAt (shapePart s) x := fun x hx => (hasDerivAt_shapePart s hx).continuousAt
  rcases lt_or_gt_of_ne hne with h | h
  · refine strictMonoOn_of_deriv_pos (convex_Icc k' k) (fun x hx => (c x (hk'.trans_le hx.1)).continuousWithinAt) (fun x hx => ?_) (left_mem_Icc.2 h.le) (right_mem_Icc.2 h.le) h
    rw [interior_Icc] at hx
    have hx0 := hk'.trans hx.1
    rw [(hasDerivAt_shapePart s hx0).deriv, ← hroot]; exact sub_pos.2 (strictAntiOn_gap hx0 hk hx.2)
  · refine strictAntiOn_of_deriv_neg (convex_Icc k k') (fun x hx => (c x (hk.trans_le hx.1)).continuousWithinAt) (fun x hx => ?_) (left_mem_Icc.2 h.le) (right_mem_Icc.2 h.le) h
    rw [interior_Icc] at hx
    have hx0 := hk.trans hx.1
    rw [(hasDerivAt_shapePart s hx0).deriv, ← hroot]; exact sub_neg.2 (strictAntiOn_gap hk hx0 hx.1)

/-- **Theorem 1** of gamma_direct.rst, first part. Where every unit failed, at two different ages at least, there is one shape `k*` with `log k* - ψ(k*) = s`, and the Gamma with that shape and the mean `x̄` of the ages
is higher than every other. -/
theorem gamma_failed_one_best (h : ∀ row ∈ rows, row.Failed) (two : ∃ a ∈ rows, ∃ b ∈ rows, a.age ≠ b.age) :
    ∃! k, 0 < k ∧ log k - psi k = logGap rows ∧ ∀ k' r', 0 < k' → 0 < r' → (k', r') ≠ (k, k / meanAge rows) →
      gammaLogLik rows k' r' < gammaLogLik rows k (k / meanAge rows) := by
  have hne : rows ≠ [] := by rintro rfl; obtain ⟨a, ha, -⟩ := two; simp at ha
  obtain ⟨u, hu1, -, hu⟩ := root_exists (logGap_pos h hne two)
  have hu0 := (logGap_pos h hne two).trans_le hu1
  refine ⟨1 / u, ⟨one_div_pos.2 hu0, hu, fun k' r' hk' hr' hd => ?_⟩, fun k' ⟨hk', e', _⟩ => ?_⟩
  · have hk := one_div_pos.2 hu0
    have step2 : ∀ k', 0 < k' → k' ≠ 1 / u → gammaLogLik rows k' (k' / meanAge rows) < gammaLogLik rows (1 / u) (1 / u / meanAge rows) := fun k' hk' hd => by
      rw [lik_mean h hne hk', lik_mean h hne hk]
      have := mul_lt_mul_of_pos_left (shapePart_lt hk hk' hu hd) (weight_pos h hne)
      unfold shapePart at this; linarith
    by_cases hr : r' = k' / meanAge rows
    · subst hr
      exact step2 k' hk' fun e => hd (by rw [e])
    · have a := lik_lt_mean h hne hk' hr' hr
      by_cases e : k' = 1 / u
      · rw [← e]; exact a
      · exact a.trans (step2 k' hk' e)
  · exact strictAntiOn_gap.injOn hk' (one_div_pos.2 hu0) (e'.trans hu.symm)

/-- **Theorem 1** of gamma_direct.rst, second part. Newton's steps for `u = 1 / k` from `2 s`: they fall, never pass the root `1 / k*`, and the share by which they are off is at most 1 at first, then at most 0.289 times the square of
the one before, so at most 0.29, 0.025, 1.8e-4, 9e-9 and 3e-17 after one to five steps. -/
theorem gamma_failed_steps (rows : List Row) {k : ℝ} (hk : 0 < k) (hroot : log k - psi k = logGap rows) :
    (∀ j, 1 / k ≤ steps (logGap rows) (j + 1) ∧ steps (logGap rows) (j + 1) ≤ steps (logGap rows) j) ∧
      steps (logGap rows) 0 / (1 / k) - 1 ≤ 1 ∧
      (∀ j, steps (logGap rows) (j + 1) / (1 / k) - 1 ≤ 0.289 * (steps (logGap rows) j / (1 / k) - 1) ^ 2) ∧
      steps (logGap rows) 1 / (1 / k) - 1 ≤ 0.29 ∧ steps (logGap rows) 2 / (1 / k) - 1 ≤ 0.025 ∧ steps (logGap rows) 3 / (1 / k) - 1 ≤ 1.8e-4 ∧
      steps (logGap rows) 4 / (1 / k) - 1 ≤ 9e-9 ∧ steps (logGap rows) 5 / (1 / k) - 1 ≤ 3e-17 := by
  have ha := one_div_pos.2 hk
  have hs : side (1 / k) = logGap rows := by unfold side; rw [one_div_one_div]; exact hroot
  exact ⟨fun j => ⟨newton_above ha hs _, newton_falls ha hs j⟩, newton_first ha hs, newton_share ha hs, newton_five ha hs⟩

/-- **Theorem 1** of gamma_direct.rst, third part. At any `u` at or above the root `1 / k*` let `δ = g(u) - s`. Then `δ ≥ 0`, and if `2 δ < u` the log-likelihood with the shape `1 / u` and the mean `x̄` is below the highest by at most
`2 D δ² / (u (u - 2 δ))`. -/
theorem gamma_failed_ceiling (h : ∀ row ∈ rows, row.Failed) (hne : rows ≠ []) {k u : ℝ} (hk : 0 < k) (hroot : log k - psi k = logGap rows) (hu : 1 / k ≤ u) :
    0 ≤ side u - logGap rows ∧ (2 * (side u - logGap rows) < u →
      gammaLogLik rows k (k / meanAge rows) - gammaLogLik rows (1 / u) (1 / u / meanAge rows) ≤
        2 * weight rows * (side u - logGap rows) ^ 2 / (u * (u - 2 * (side u - logGap rows)))) := by
  have ha := one_div_pos.2 hk
  have hu0 := ha.trans_le hu
  have hs : side (1 / k) = logGap rows := by unfold side; rw [one_div_one_div]; exact hroot
  have h0 := rise_nonneg ha hs hu
  refine ⟨h0, fun h2 => ?_⟩
  set δ := side u - logGap rows with hδ
  -- the way to the root
  have way : u - 1 / k ≤ 2 * δ := by
    have m : MonotoneOn (fun x => side x - x / 2) (Icc (1 / k) u) := by
      refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc _ u) (f' := fun x => spread (1 / x) - 1 / 2)
        (fun x hx => ((hasDerivAt_side (ha.trans_le hx.1)).continuousAt.sub (by fun_prop)).continuousWithinAt) (fun x hx => ?_) fun x hx => ?_
      · exact ((hasDerivAt_side (ha.trans_le (interior_subset hx).1)).sub ((hasDerivAt_id x).div_const 2)).hasDerivWithinAt
      · linarith [(spread_bounds (one_div_pos.2 (ha.trans_le (interior_subset hx).1))).1]
    have := m (left_mem_Icc.2 hu) (right_mem_Icc.2 hu) hu
    simp only [hs] at this; linarith
  have hk' := one_div_pos.2 hu0
  have hkk : 1 / u ≤ k := by rw [div_le_iff₀ hu0]; rw [div_le_iff₀ hk] at hu; linarith
  have dist : k - 1 / u ≤ 2 * δ / (u * (u - 2 * δ)) := by
    have hp : 0 < u - 2 * δ := by linarith
    have a : k ≤ 1 / (u - 2 * δ) := by rw [le_div_iff₀ hp]; have : k * (1 / k) = 1 := by field_simp
                                       nlinarith
    have b : 1 / (u - 2 * δ) - 1 / u = 2 * δ / (u * (u - 2 * δ)) := by field_simp; ring
    linarith
  -- between the two the slope is at most `δ`
  have mono : MonotoneOn (fun x => δ * x - shapePart (logGap rows) x) (Icc (1 / u) k) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc _ k) (f' := fun x => δ - (gap x - logGap rows))
      (fun x hx => ((continuousAt_const.mul continuousAt_id).sub (hasDerivAt_shapePart _ (hk'.trans_le hx.1)).continuousAt).continuousWithinAt) (fun x hx => ?_) fun x hx => ?_
    · exact ((((hasDerivAt_id x).const_mul δ).sub (hasDerivAt_shapePart _ (hk'.trans_le (interior_subset hx).1))).congr_deriv (by simp)).hasDerivWithinAt
    · have h1 := (interior_subset hx).1
      have : gap x ≤ gap (1 / u) := strictAntiOn_gap.antitoneOn hk' (hk'.trans_le h1) h1
      have e : gap (1 / u) = side u := rfl
      rw [e] at this; linarith
  have q := mono (left_mem_Icc.2 hkk) (right_mem_Icc.2 hkk) hkk
  have hw := weight_pos h hne
  have q2 : shapePart (logGap rows) k - shapePart (logGap rows) (1 / u) ≤ δ * (2 * δ / (u * (u - 2 * δ))) := by
    have := mul_le_mul_of_nonneg_left dist h0
    simp only at q; linarith
  rw [lik_mean h hne hk, lik_mean h hne hk']
  have q3 := mul_le_mul_of_nonneg_left q2 hw.le
  unfold shapePart at q3
  have e : weight rows * (δ * (2 * δ / (u * (u - 2 * δ)))) = 2 * weight rows * δ ^ 2 / (u * (u - 2 * δ)) := by ring
  linarith

/-- What gamma_direct.rst says before Theorem 1: `s` is never below 0, and it is 0 exactly where all failures are at one age. Then no Gamma is the best: for each there is a higher one. -/
theorem gamma_failed_one_age (h : ∀ row ∈ rows, row.Failed) (hne : rows ≠ []) :
    0 ≤ logGap rows ∧ (logGap rows = 0 ↔ ∀ a ∈ rows, ∀ b ∈ rows, a.age = b.age) ∧
      (logGap rows = 0 → ∀ k r, 0 < k → 0 < r → ∃ k' r', 0 < k' ∧ 0 < r' ∧ gammaLogLik rows k r < gammaLogLik rows k' r') := by
  refine ⟨logGap_nonneg h hne, ⟨fun h0 a ha b hb => (logGap_zero h hne h0 a ha).trans (logGap_zero h hne h0 b hb).symm, fun one => ?_⟩, fun h0 k r hk hr => ?_⟩
  · by_contra hd
    have hp := lt_of_le_of_ne (logGap_nonneg h hne) (Ne.symm hd)
    -- all ages are one, so it is the mean and every term is 0
    obtain ⟨a, ha⟩ := List.exists_mem_of_ne_nil rows hne
    have hap := Failed.age_pos (h a ha)
    have hw := weight_pos h hne
    have hs : ageSum rows = a.age * weight rows := by
      unfold ageSum weight; rw [← List.sum_map_mul_left]
      exact congrArg List.sum (List.map_congr_left fun row hr => by rw [one row hr a ha, mul_comm])
    have hl : logSum rows = log a.age * weight rows := by
      unfold logSum weight; rw [← List.sum_map_mul_left]
      exact congrArg List.sum (List.map_congr_left fun row hr => by rw [one row hr a ha, mul_comm])
    have : logGap rows = 0 := by unfold logGap meanAge; rw [hs, hl]; field_simp; ring
    exact hd this
  · have hm := meanAge_pos h hne
    have hw := weight_pos h hne
    refine ⟨k + 1, (k + 1) / meanAge rows, by linarith, by positivity, ?_⟩
    have a : gammaLogLik rows k r ≤ gammaLogLik rows k (k / meanAge rows) := by
      by_cases hd : r = k / meanAge rows
      · rw [hd]
      · exact (lik_lt_mean h hne hk hr hd).le
    refine a.trans_lt ?_
    rw [lik_mean h hne hk, lik_mean h hne (by linarith : 0 < k + 1), h0]
    have rise : shapePart 0 k < shapePart 0 (k + 1) := by
      refine strictMonoOn_of_deriv_pos (convex_Icc k (k + 1)) (fun x hx => (hasDerivAt_shapePart 0 (hk.trans_le hx.1)).continuousAt.continuousWithinAt) (fun x hx => ?_)
        (left_mem_Icc.2 (by linarith)) (right_mem_Icc.2 (by linarith)) (by linarith)
      rw [interior_Icc] at hx
      have hx0 := hk.trans hx.1
      rw [(hasDerivAt_shapePart 0 hx0).deriv, sub_zero]
      have := (beta_bounds hx0).1
      unfold beta at this
      exact (pos_iff_pos_of_mul_pos (a := x) (b := gap x) (by unfold gap; linarith)).1 hx0
    have := mul_lt_mul_of_pos_left rise hw
    unfold shapePart at this; linarith

end Surpyval.GammaDirectFailed

#print axioms Surpyval.GammaDirectFailed.gamma_failed_one_best
#print axioms Surpyval.GammaDirectFailed.gamma_failed_steps
#print axioms Surpyval.GammaDirectFailed.gamma_failed_ceiling
#print axioms Surpyval.GammaDirectFailed.gamma_failed_one_age
